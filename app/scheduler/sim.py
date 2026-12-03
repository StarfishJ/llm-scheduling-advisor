# Scheduling simulator (same logic as proposal_checks/idea1_matrix.py, validated at ~5% mean-latency error on text-only runs).
# A request holds one of B slots for output_len + ALPHA*input_len decode steps; admitting it stalls the active batch by
# BETA*input_len/len(active) steps (prefill). Non-preemptive. Ordering uses the predicted output length; time uses the true one.
import numpy as np
ALPHA = BETA = 0.02

def simulate(L, I, arr, B, rule, pred, step_s, cap_s=None):
    work = L + ALPHA * I; N = len(L); p = np.maximum(pred, 1)
    start, end = np.zeros(N), np.zeros(N); rem = np.full(B, np.inf); who = np.full(B, -1); waiting = []; i = 0; t = 0.0
    while i < N or waiting or (who >= 0).any():
        while i < N and arr[i] <= t + 1e-12: waiting.append(i); i += 1
        free = np.where(who < 0)[0]
        while len(free) and waiting:
            w = np.array(waiting)
            if rule == "FCFS": k = 0
            elif rule == "short-first": k = int(np.argmin(p[w]))
            elif rule == "aging": k = int(np.argmax((t - arr[w] + p[w]) / p[w]))
            else:   # wait cap: anyone who has waited longer than cap_s goes first, otherwise shortest predicted first
                over = np.where((t - arr[w]) * step_s > cap_s)[0]; k = int(over[0]) if len(over) else int(np.argmin(p[w]))
            j = waiting.pop(k); n_act = int((who >= 0).sum()); start[j] = t
            if n_act: t += BETA * I[j] / n_act
            sl = free[0]; free = free[1:]; who[sl] = j; rem[sl] = work[j]
        act = who >= 0
        if not act.any():
            if i < N: t = arr[i]; continue
            break
        dt = rem[act].min()
        if i < N and arr[i] - t < dt: dt = max(arr[i] - t, 0.0)
        t += dt; rem[act] -= dt
        for sl in np.where(act & (rem <= 1e-9))[0]: end[who[sl]] = t; who[sl] = -1; rem[sl] = np.inf
    lat, wait = (end - arr) * step_s, (start - arr) * step_s
    return dict(mean_lat=lat.mean(), p90_lat=np.quantile(lat, .9), max_wait=wait.max(), wait_under_10s=np.mean(wait < 10))

def arrivals(work, B, load, rng):
    # Poisson arrivals at `load` x server capacity; "burst" = everything arrives at once (e.g. a batch job)
    return np.zeros(len(work)) if load == "burst" else np.cumsum(rng.exponential(1 / (load * B / work.mean()), len(work)))
