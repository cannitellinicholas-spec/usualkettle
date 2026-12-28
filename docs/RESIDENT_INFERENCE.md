# Resident CPU and GPU inference on Linux

This optional profile targets two single-process llama-server services on a shared 32 GB workstation. It bounds host prompt caches, caps context checkpoints and asks the CPU loader to read the model into allocated memory. It does not lock physical pages. A file-backed CPU model under memory pressure can reread gigabytes while its own swap use stays at zero.

## Check capacity first

* Require Linux cgroup v2, systemd, Python 3.9+ and access to the service processes' /proc entries. Check each binary's help and startup logs for the matching environment variables. Verify that the CPU build supports `--load-mode none` for non-mapped loading. Remove conflicting command-line settings. The checker rejects overrides even if they specify the same value.
* Budget measured peak RAM for CPU weights and repacking, GPU host buffers, KV, caches, checkpoints, load-time allocations, other services and the OS. Test with all intended slots decoding. Leave at least 2 GiB available throughout and extra space for variation. A limit on prompt cache alone does not bound a server's total memory.
* The monitor expects host swap to be disabled at runtime. Host swap policy is separate from the per-service drop-ins. Do not turn off occupied swap under pressure. Drain work and free sufficient RAM first. A host with no swap can kill services when memory runs out. Reduce model, context or concurrency if the working sets do not fit.
* The examples set 512 MiB of prompt cache per service and four context checkpoints per slot. Smaller caches can cause additional prompt processing. Measure cache reuse and time to first token before adopting this profile.

## Install on a drained host

Save existing unit definitions and drop-ins. These examples use the service names below. Adapt both the drop-ins and the checker arguments for other names. Review settings such as MemoryHigh and MemoryMax against the host's actual requirements.

```sh
sudo install -d /etc/systemd/system/glimmer.service.d /etc/systemd/system/usualkettle.service.d
sudo install -m 644 configs/systemd/70-glimmer-memory.conf /etc/systemd/system/glimmer.service.d/70-inference-memory.conf
sudo install -m 644 configs/systemd/70-kettle-memory.conf /etc/systemd/system/usualkettle.service.d/70-inference-memory.conf
sudo install -m 755 tools/kettle_memory_check.py /usr/local/sbin/kettle-memory-check
sudo install -m 644 configs/systemd/kettle-memory-check.service configs/systemd/kettle-memory-check.timer /etc/systemd/system/
sudo systemctl daemon-reload
```

After confirming there are no active requests or new submissions, restart one service at a time. Wait for model readiness and verify the expected model, cache settings, slot count and remaining RAM before starting the other service. Verify the CPU server no longer maps the GGUF. Test the check manually after warm-up and again during simultaneous decoding.

```sh
sudo /usr/local/sbin/kettle-memory-check --cache-ceiling-mib 512 --checkpoint-ceiling 4 --interval 5 --json
sudo systemctl start kettle-memory-check.service
sudo journalctl -u kettle-memory-check.service -n 10 --no-pager
```

After the manual checks succeed, enable periodic reporting with `sudo systemctl enable --now kettle-memory-check.timer`. The timer starts five minutes after boot and runs roughly two minutes after each check completes. It writes results to the journal. It never changes a setting, submits a request, cancels work or restarts a model.

## Interpret a result

* Exit 0 means both endpoints of the sample passed. Exit 1 means a policy violation or incomplete evidence. Exit 2 indicates bad arguments. An idle pass cannot validate residency during decoding. Confirm advancing token counts separately and also check output correctness.
* The checker verifies host swap and available RAM, service identity, one process per service cgroup, swap limits and use, recorded OOM events, explicit environment limits and absence of a CPU GGUF mapping. It rejects changes of process identity and counter resets.
* The five-second defaults flag CPU main-process disk reads above 16 MiB/s or CPU cgroup file refaults above 1,024/s. These provisional thresholds measure all corresponding activity, including unrelated reads by that service. Investigate sustained increases after warm-up. Averages can hide brief bursts and the timer can miss activity between samples. CPU usage is expressed as a percentage of one core.
* In one 32 GB validation, four GPU slots and one CPU slot decoded together for about 23 seconds. The CPU service showed zero additional read bytes or file refaults, with over 7 GiB of host memory available. This short test does not cover every context size, startup peak or long-running workload.

## Rollback and offline tests

Disable the timer with `sudo systemctl disable --now kettle-memory-check.timer`. Drain traffic, restore saved drop-ins and any modified unit definitions, reload systemd and restart one service at a time. Remove newly installed monitor files if no longer needed. Verify health and capacity before resuming work. The examples do not edit boot-time swap policy.

Run the offline suite from the repository root.

```sh
python3 -B -m unittest discover -s tests -p 'test_kettle_memory_check.py'
```
