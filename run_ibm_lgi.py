#!/usr/bin/env python3
"""Measure three-time LG averages on one IBM qubit, or test locally."""

import argparse
from getpass import getpass
import json
import math
from pathlib import Path

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.primitives import BackendSamplerV2
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.accounts.exceptions import AccountNotFoundError
from qiskit_ibm_runtime.circuit import MidCircuitMeasure


# Each entry identifies which observable is measured at each time.
CONTEXTS = {
    "C12": {0: "Z", 1: "Z"},
    "C23": {1: "Z", 2: "Z"},
    "C13": {0: "Z", 2: "Z"},
    "mS": {1: "X"},
    "TS": {0: "Z", 1: "X", 2: "Z"},
}
PAIR_CONTEXTS = {name: CONTEXTS[name] for name in ("C12", "C23", "C13")}


def make_circuits(gaps, use_measure_2, contexts=CONTEXTS, angle=0.0, skipped_slot_dt=0):
    circuits = []
    for name, measurements in contexts.items():
        circuit = QuantumCircuit(QuantumRegister(1, "q"),
                                 ClassicalRegister(len(measurements), "out"), name=name)
        circuit.h(0)  # Prepare the +1 eigenstate of X.
        circuit.barrier()
        last_time = max(measurements)
        for time in range(last_time + 1):
            if time:
                circuit.barrier()
                if gaps[time - 1]:
                    circuit.delay(gaps[time - 1], 0, unit="dt")
                if angle:
                    circuit.rx(angle, 0)
                circuit.barrier()
            if time not in measurements:
                if skipped_slot_dt:
                    # Pad an omitted readout with its nominal instruction duration.
                    circuit.delay(skipped_slot_dt, 0, unit="dt")
                continue
            bit = list(measurements).index(time)
            x_basis = measurements[time] == "X"
            if x_basis:
                circuit.h(0)
            if time < last_time and use_measure_2:
                circuit.append(MidCircuitMeasure(), [0], [bit])
            else:
                circuit.measure(0, bit)
            if x_basis and time < last_time:
                circuit.h(0)  # Return the postmeasurement state to the X basis.
        circuits.append(circuit)
    return circuits


def analyze(count_tables):
    means, errors = {}, {}
    for name, counts in count_tables.items():
        n = sum(counts.values())
        # The product of all recorded signs is invariant under bit reversal.
        mean = sum((-1) ** key.count("1") * count for key, count in counts.items()) / n
        means[name] = mean
        errors[name] = math.sqrt(max(0.0, 1 - mean**2) / max(1, n - 1))
    a, b, c = (means[name] for name in PAIR_CONTEXTS)
    k = [a + b - c, a - b + c, -a + b + c, -a - b - c]
    lg = max(0.0, max(k) - 1) / 4
    # Each K uses each of the three independent pair estimates once.
    k_se = math.hypot(*(errors[name] for name in PAIR_CONTEXTS))
    result = {"averages": means, "counting_standard_errors": errors,
              "K": k, "K_counting_standard_error": k_se, "N_LG": lg}
    if "mS" in means and "TS" in means:
        m, t = means["mS"], means["TS"]
        result["N_QS"] = sum(max(0.0, math.hypot(a + p*b, m + p*t) - 1 - p*c)
                             for p in (1, -1)) / 4
    return result


def connect(instance_name):
    options = {"channel": "ibm_quantum_platform", "instance": "auto",
               "plans_preference": ["open"]}
    try:
        service = QiskitRuntimeService(**options)
    except AccountNotFoundError:
        token = getpass("IBM Cloud API key (hidden): ").strip()
        if not token:
            raise SystemExit("An IBM Cloud API key or a saved Qiskit account is required.")
        options["token"] = token
        service = QiskitRuntimeService(**options)
    if instance_name:
        matches = [entry for entry in service.instances()
                   if entry.get("plan", "").lower() == "open"
                   and instance_name in (entry["name"], entry["crn"])]
        if len(matches) != 1:
            raise SystemExit("Use the name or CRN of a single IBM Open Plan instance.")
        options["instance"] = matches[0]["crn"]
        service = QiskitRuntimeService(**options)
    open_instances = {entry["crn"] for entry in service.instances()
                      if entry.get("plan", "").lower() == "open"}
    if service.active_instance() not in open_instances:
        raise SystemExit("The active instance is outside IBM's Open Plan.")
    return service


def pulse_grid(backend):
    target = backend.target
    return math.lcm(target.granularity, target.pulse_alignment, target.acquire_alignment)


def pulse_gaps(backend, ns):
    target = backend.target
    grid = pulse_grid(backend)
    return tuple(
        max(math.ceil(target.min_length / grid),
            round(value * 1e-9 / backend.dt / grid), 1) * grid if value else 0
        for value in ns
    )


def choose_qubit(backend, requested):
    def score(q):
        props = backend.target["measure"].get((q,))
        return props.error if props is not None and props.error is not None else 1.0

    faulty = set(backend.properties().faulty_qubits())
    candidates = [q for q in range(backend.num_qubits)
                  if q not in faulty
                  and backend.target.instruction_supported("measure", (q,))
                  and backend.target.instruction_supported("sx", (q,))]
    if requested is not None:
        if requested not in candidates:
            raise SystemExit(f"Qubit {requested} is unavailable on {backend.name}.")
        return requested
    if not candidates:
        raise SystemExit(f"No operational qubit with the required gates on {backend.name}.")
    return min(candidates, key=score)


def result_dict(job, settings):
    result = job.result()
    order = settings.get("commands_in_result_order")
    if order is None:
        known_orders = {len(PAIR_CONTEXTS): list(PAIR_CONTEXTS), len(CONTEXTS): list(CONTEXTS)}
        order = known_orders.get(len(result))
    if order not in (list(PAIR_CONTEXTS), list(CONTEXTS)) or len(result) != len(order):
        raise SystemExit("The job does not have the expected LG circuit order.")
    counts = {name: pub.data.out.get_counts() for name, pub in zip(order, result)}
    if any(any(len(bits) != len(CONTEXTS[name]) for bits in table)
           for name, table in counts.items()):
        raise SystemExit("Unexpected bit-register width in the returned counts.")
    return {**settings, "counts": counts, **analyze(counts)}


def save(job, settings, output):
    data = result_dict(job, settings)
    path = output or Path(f"ibm_lgi_{settings['job_id']}.json")
    path.write_text(json.dumps(data, indent=2) + "\n")
    for name, value in data["averages"].items():
        print(f"{name:3s} = {value:+.6f} +/- {data['counting_standard_errors'][name]:.6f} (counting SE)")
    print("K1, K2, K3, K4:", ", ".join(f"{k:+.6f}" for k in data["K"]))
    print(f"Counting SE of each K: {data['K_counting_standard_error']:.6f}")
    print(f"N_LG = {data['N_LG']:.6f}")
    if "N_QS" in data:
        print(f"N_QS = {data['N_QS']:.6f}")
    print(f"Counts and results: {path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=8000)
    parser.add_argument("--lg-only", action="store_true",
                        help="Run only C12, C23, C13 with X rotations between time slots.")
    parser.add_argument("--angle-deg", type=float, default=60.0,
                        help="Rotation angle per interval in --lg-only mode. Default: 60.")
    parser.add_argument("--remaining-ru", type=float, default=0.98,
                        help="Remaining Open Plan budget used for the local usage check.")
    parser.add_argument("--idle-ns", nargs=2, type=float, default=(21.333, 21.333),
                        metavar=("FIRST", "SECOND"))
    parser.add_argument("--backend", help="IBM backend name. Default: least busy compatible backend.")
    parser.add_argument("--qubit", type=int, help="Physical qubit index. Default: lowest reported readout error.")
    parser.add_argument("--instance", help="IBM Open Plan instance name or CRN.")
    parser.add_argument("--submit", action="store_true", help="Prompt for confirmation and submit one job.")
    parser.add_argument("--local", action="store_true", help="Run an ideal simulator with no IBM usage.")
    parser.add_argument("--job-id", help="Retrieve an existing job without submitting again.")
    parser.add_argument("--output", type=Path, help="Destination for the counts and results JSON.")
    args = parser.parse_args()
    if args.shots <= 0 or not all(math.isfinite(x) and x >= 0 for x in args.idle_ns):
        parser.error("Use positive shots and finite, nonnegative idle intervals.")
    if not math.isfinite(args.angle_deg) or not math.isfinite(args.remaining_ru) or args.remaining_ru <= 0:
        parser.error("Use a finite rotation angle and a positive RU balance.")
    if args.local and (args.submit or args.job_id):
        parser.error("--local runs separately from --submit and --job-id.")
    if args.submit and args.job_id:
        parser.error("Use --job-id by itself to retrieve a previous submission.")

    contexts = PAIR_CONTEXTS if args.lg_only else CONTEXTS
    angle = math.radians(args.angle_deg) if args.lg_only else 0.0

    if args.local:
        backend = BasicSimulator()
        circuits = transpile(make_circuits((0, 0), False, contexts, angle), backend)
        sampler = BackendSamplerV2(backend=backend, options={"seed_simulator": 1234})
        save(sampler.run(circuits, shots=args.shots), {"job_id": "local", "backend": "ideal"},
             args.output)
        return

    service = connect(args.instance)
    if args.job_id:
        job = service.job(args.job_id)
        path = Path(f"ibm_lgi_{args.job_id}_submission.json")
        settings = json.loads(path.read_text()) if path.exists() else {"job_id": args.job_id}
        save(job, settings, args.output)
        return

    options = {"operational": True, "simulator": False, "dynamic_circuits": True}
    if args.backend:
        options["name"] = args.backend
    backend = service.least_busy(**options)
    qubit = choose_qubit(backend, args.qubit)
    gaps = pulse_gaps(backend, args.idle_ns)
    use_measure_2 = backend.target.instruction_supported("measure_2", (qubit,))
    skipped_slot_dt = 0
    if args.lg_only:
        readout = "measure_2" if use_measure_2 else "measure"
        props = backend.target[readout].get((qubit,))
        if props is None or props.duration is None:
            raise SystemExit("This backend does not report the mid-circuit readout duration.")
        grid = pulse_grid(backend)
        skipped_slot_dt = math.ceil(max(backend.target.min_length,
                                        props.duration / backend.dt) / grid) * grid
    circuits = make_circuits(gaps, use_measure_2, contexts, angle, skipped_slot_dt)
    manager = generate_preset_pass_manager(backend=backend, initial_layout=[qubit],
                                           optimization_level=0)
    compiled = manager.run(circuits)
    if not all(circuit.num_clbits == len(measurements)
               for circuit, measurements in zip(compiled, contexts.values())):
        raise SystemExit("The compiled circuits have unexpected numbers of output bits.")

    rep_delay = backend.configuration().default_rep_delay
    reset = backend.target["reset"].get((qubit,)) if "reset" in backend.target else None
    init_time = (reset.duration if reset is not None else None) or 0
    # IBM's generic estimate uses 350 us per shot. Allow at least that much,
    # plus 2 s of overhead per circuit as headroom for multiple sub-jobs.
    per_shot_times = [max(350e-6, rep_delay + init_time + circuit.estimate_duration(backend.target))
                      for circuit in compiled]
    estimate = 2 * len(compiled) + args.shots * sum(per_shot_times)
    print(f"{backend.name}, qubit {qubit}, {len(compiled)} circuits x {args.shots:,} shots")
    idle_ns = [round(t * backend.dt * 1e9, 4) for t in gaps]
    print(f"Programmed idle gaps: {idle_ns[0]} and {idle_ns[1]} ns")
    skipped_slot_ns = skipped_slot_dt * backend.dt * 1e9
    if args.lg_only:
        print(f"X rotation per interval: {args.angle_deg:g} degrees")
        print(f"Idle padding at skipped readouts: {skipped_slot_ns:g} ns")
    print(f"Estimated usage with overhead allowance: {estimate:.1f} s ({estimate / 60:.3f} RU)")
    print("IBM's actual usage depends on backend execution. The estimate is not a quota cap.")
    if estimate >= 0.75 * args.remaining_ru * 60:
        raise SystemExit(f"This estimate leaves too little of the {args.remaining_ru:g} RU balance. Reduce --shots.")
    if not args.submit:
        return
    if input("Submit this single IBM Open Plan job? [y/N] ").strip().lower() not in {"y", "yes"}:
        return
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(compiled, shots=args.shots)
    job_id = job.job_id()
    settings = {"job_id": job_id, "backend": backend.name, "qubit": qubit,
                "shots_per_circuit": args.shots, "programmed_idle_ns": idle_ns,
                "rotation_deg_per_interval": args.angle_deg if args.lg_only else 0.0,
                "skipped_readout_padding_ns": skipped_slot_ns,
                "mid_circuit_instruction": "measure_2" if use_measure_2 else "measure",
                "commands_in_result_order": list(contexts)}
    Path(f"ibm_lgi_{job_id}_submission.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Job ID: {job_id}", flush=True)
    print(f"To retrieve later, run this script with --job-id {job_id}.", flush=True)
    save(job, settings, args.output)
    try:
        usage = job.usage(resource_units=True)
        if usage:
            print(f"IBM reported usage: {usage:.3f} RU")
    except Exception as error:
        print(f"Results saved. Usage metadata could not be retrieved ({type(error).__name__}).")


if __name__ == "__main__":
    main()
