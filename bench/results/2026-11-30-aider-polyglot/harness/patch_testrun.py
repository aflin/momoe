"""On mo: Aider's benchmark runs each test command with subprocess.run(timeout=180), which kills only the command
itself - a test program under cargo / gradle / npm went on (Inkling's Rust forth: 68 GB after 18 minutes).  This runs
the command in its own session, polls the session's resident memory each second, and kills the whole session at the
timeout or above MEM_CAP_GB; both raise subprocess.TimeoutExpired, which the harness reports as "Tests timed out!"
as before."""
p = "/usr/local/src/momoe/bench-tools/aider/benchmark/benchmark.py"
s = open(p).read()
old = """    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
        cwd=testdir,
        encoding="utf-8",
        errors="replace",
    )
"""
new = """    result = run_capped(command, timeout, testdir)
"""
assert s.count(old) == 1
s = s.replace(old, new)
helper = '''

MEM_CAP_GB = 16      # a test run's processes together (resident memory); mo: patched in, see run_capped


def _session_rss_gb(sid):
    import os
    total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if int(fields[3]) != sid:          # field 6 of stat: the session id (after the comm field)
                continue
            with open(f"/proc/{pid}/statm") as f:
                total += int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            continue
    return total / 2**30


def run_capped(command, timeout, cwd):
    """subprocess.run(command, timeout) in its own session; the whole session is killed at the timeout or when its
    resident memory passes MEM_CAP_GB (both: subprocess.TimeoutExpired, as subprocess.run raised)."""
    import os
    import signal
    import time
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd,
                            encoding="utf-8", errors="replace", start_new_session=True)
    out = []
    import threading
    reader = threading.Thread(target=lambda: out.append(proc.stdout.read()), daemon=True)
    reader.start()
    t0 = time.time()
    why = None
    while proc.poll() is None:
        if time.time() - t0 > timeout:
            why = "timeout"
        elif _session_rss_gb(proc.pid) > MEM_CAP_GB:
            why = f"more than {MEM_CAP_GB} GB of memory"
        if why:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            print(f"Tests stopped: {why}")
            raise subprocess.TimeoutExpired(command, timeout)
        time.sleep(1)
    try:                                        # the command ended: anything it left behind in its session goes too
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    reader.join(timeout=10)
    return subprocess.CompletedProcess(command, proc.returncode, out[0] if out else "")
'''
anchor = "\ndef run_unit_tests("
assert s.count(anchor) == 1
s = s.replace(anchor, helper + "\n" + anchor, 1)
open(p, "w").write(s)
print("patched")
