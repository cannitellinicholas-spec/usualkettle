# M06 and Glimmer on one machine

These measurements use the [M06 CPU service](M06-SERVICE.md) with KAT-Coder V2.5 Dev. The faster host runs refitted KQ3S with MTP3. The other uses Q3_K_M with adaptive SAM8. Each has one CPU slot, six decode workers, seven batch workers and a separate four-slot Glimmer GPU service.

## Active-load measurements

| CPU and GPU | Glimmer clients | Duration | All requests in flight | Kettle prefill | Kettle decode | Kettle wall | Strict Kettle checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| i9-13900KF and 3090 Ti | 1 | 100 s | 99.96% | 122.98 | 22.35 | 11.46 | 38/45 |
| i9-10900 and 3090 | 1 | 100 s | 99.96% | 66.96 | 17.34 | 7.18 | 23/29 |
| i9-13900KF and 3090 Ti | 4 | 120 s | 99.90% | 107.54 | 19.75 | 9.92 | 40/47 |
| i9-10900 and 3090 | 4 | 120 s | 99.92% | 63.13 | 16.40 | 6.83 | 26/33 |

Rates are tokens per second. Each client repeatedly submits ten short, checkable Python and JSON tasks, with caching off, temperature zero and a new prefix for subsequent cycles. A system instruction asks Kettle for parser-ready text. The JSON tasks use schema constraints. Glimmer has a separate 2,048-token budget that allows reasoning before a visible answer. Kettle has 192 tokens. Overlap counts concurrent outstanding requests, including input processing. Prefill uses total prompt tokens and prompt time. Decode divides total generated tokens minus one per completion by service decode seconds. Wall rate includes input processing and request overhead. The 25.94 tok/s short smoke test on the faster CPU used only 33 decode intervals with Glimmer loaded.

Both 120-second windows used the stock 450 W and 350 W GPU settings, respectively. Peak sampled package-plus-board estimates were 569 W and 497 W. The corresponding CPU maxima were 64°C and 76°C, and GPU core maxima were 77.81°C and 76°C. No sampled alarm, swap or service quota appeared during either complete window. The guard uses the hotter available CPU reading. NVIDIA's instantaneous readings can differ from the reported averages. See [NVIDIA telemetry definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) and [Linux powercap counters](https://docs.kernel.org/power/powercap/powercap.html).

The tests found two recurrent problems with generated JSON, interval merging and FIFO state tracking. Correct framing can still contain wrong values. A stricter system instruction and schema improved Kettle from four to eight correct answers on the same first ten prompts on both hosts. Repeated cases do not establish general coding accuracy.

**Interference remains material.** In a separate alternating AB/BA test with 16 complete pairs on the faster host, four concurrent 512-token Glimmer requests produced 529.90 aggregate wall tok/s alone and 460.50 alongside Kettle. The mean paired slowdown was 13.05%, with one-sided 95% bounds of 11.76% and 14.34%. That fails the [1.7% target](EVALUATION.md). CPU decode was 22.87 tok/s in the dual arms with a fixed token budget. Pinning the main GPU dispatch thread to a separate physical core did not recover the loss in a four-pair pilot. The original affinity was restored. Thermal signals interrupted the second host's matched comparisons. There is no full paired estimate for it.

These are bounded, successful windows. A warm start on the second host reached a 77°C CPU warning, and a later warm check reached 79°C on the Dell CPU sensor. The test clients stopped and the guard restored full CPU capacity after cooling. The second host's complete five-client run started after cooling. None of this establishes uninterrupted performance over hours.

## Independent guard

The guard requires one NVIDIA board with the queried fields, Intel package 0 energy, Linux coretemp, systemd and the unified CPU controller under system.slice. It reads sensors every half second and never writes hardware settings. The CPU and GPU drivers retain their configured limits. Status is written atomically to /run/kettle-coexist/status.json.

The power estimate is the CPU package energy delta divided by elapsed time plus the larger of the reported instantaneous and average board watts. It omits other components and can miss spikes. It cannot measure PSU input, output or rail voltage. The component thresholds below are local policy for this pair of systems. Review for other hosts.

| Signal | First relief | Critical | Emergency |
|---|---:|---:|---:|
| Hottest package or configured Dell CPU sensor | cutoff minus 3°C | cutoff minus 1°C | cutoff |
| GPU core | 80°C | 82°C | 83°C |
| Component estimate | 750 W | 775 W | 800 W |
| Available memory below | 3072 MiB | 2560 MiB | 1536 MiB |
| Kettle runtime CPU quota | 400% | 150% | 15% |

100% represents one logical CPU. Normal operation has no quota. Used swap triggers at least first relief. Lost telemetry, a hardware power brake, hardware thermal slowdown or an increasing alarm counter triggers emergency relief. An isolated software thermal flag below 70°C, while board draw is falling below half the configured limit, gets a second reading after 80 ms if the other sensors are cool. It must clear with unchanged counters, otherwise relief applies. Normal software power limiting is recorded separately. Recovery requires eight continuous cool seconds per step. The guard never stops Glimmer or restarts either model. Production clients may keep running at the reduced rate. The measurement clients end their own test on a guard warning. Its service watchdog restarts the guard on failure. An unknown existing quota is left alone and blocks the checked client. Reserve this service's runtime quota settings for the guard.

### Install on a compatible system

Inspect the units first. The inference unit must be named usualkettle.service. The CPU cutoff defaults to 80°C. Use a root-owned /etc/default/kettle-coexist containing KETTLE_GUARD_ARGS="--cutoff 85" for the tested 13900KF host or KETTLE_GUARD_ARGS="--cutoff 80 --require-dell" on the 10900 host. Check that the settings and installation paths are unoccupied. Check sensors before enabling. Require swap disabled and an initially unrestricted CPU quota.

~~~sh
sudo install -m 0755 tools/kettle_coexist.py /usr/local/sbin/kettle-coexist
sudo /usr/bin/python3 -I -B /usr/local/sbin/kettle-coexist --sample
sudo install -m 0644 configs/systemd/kettle-coexist.service /etc/systemd/system/
sudo install -D -m 0644 configs/systemd/94-coexist.conf /etc/systemd/system/usualkettle.service.d/94-coexist.conf
sudo systemctl daemon-reload
sudo systemctl enable --now kettle-coexist.service
cat /run/kettle-coexist/status.json
cat /sys/fs/cgroup/system.slice/usualkettle.service/cpu.max
sudo install -m 0755 tools/kettle_checked.py /usr/local/bin/kettle-checked
~~~

Confirm a recent timestamp, test_ok true, level zero and max CPU time. The drop-in limits inference restart attempts to three per five minutes. It orders service startup without waiting for model readiness. A separate memory timer can check resident weights and file reads. Match its cache and checkpoint settings to the deployed service.

To roll back while cool, disable the guard, remove only its unit, drop-in and dedicated environment file, and reload systemd. Restore the original runtime CPU settings. For a previously unlimited unit the command is given below. Verify both inference PIDs and the cgroup afterward.

~~~sh
sudo systemctl disable --now kettle-coexist.service
sudo systemctl set-property --runtime usualkettle.service CPUQuota= CPUQuotaPeriodSec=
~~~

## Optional checked output

~~~sh
printf '%s\n' 'Return only the JSON array of integers 1 through 4.' | kettle-checked array --agree
~~~

Pass python, array or object. Without --agree this command checks Kettle completion and syntax. With --agree it also asks the local Glimmer service and requires the same answer. JSON object keys can be reordered. Numeric spellings, array order and types must match. Python comparison preserves formatting except one final newline. On a five-example check on each machine, this returned three matching, correct answers and withheld both conflicting ones. The second machine needed a cooldown before the last two examples. The tool never executes generated code. Missing capacity, a guard warning, a partial response, invalid syntax or disagreement returns a nonzero status with no answer on stdout. Keep checking the exit status before using any output. Agreement can miss shared errors. Direct model API traffic is unchanged. Use [kettle-rename](PARAMETER-RENAME.md) for supported literal-sensitive parameter edits.
