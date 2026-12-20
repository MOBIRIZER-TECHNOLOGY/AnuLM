"""tools/train_queue.py: which step comes next, and the jobs file itself."""
from tools import train_queue as q


def job(name, *files, needs=()):
    return {"name": name, "needs": list(needs), "steps": [{"name": f, "run": "true", "done": {"file": f, "has": "DONE"}} for f in files]}


def test_goes_on_at_the_first_unfinished_step(tmp_path):
    jobs = [job("a", "a1", "a2"), job("b", "b1", needs=["a"])]
    (tmp_path / "a1").write_text("DONE")
    (tmp_path / "a2").write_text("half")                  # a result that was cut off is not finished
    assert q.next_step(jobs, set(), tmp_path)[1]["name"] == "a2"
    (tmp_path / "a2").write_text("DONE")
    assert q.next_step(jobs, set(), tmp_path)[0]["name"] == "b"
    (tmp_path / "b1").write_text("DONE")
    assert q.next_step(jobs, set(), tmp_path) is None


def test_a_failed_job_stops_only_the_jobs_that_need_it(tmp_path):
    jobs = [job("a", "a1"), job("b", "b1", needs=["a"]), job("c", "c1")]
    assert q.next_step(jobs, {"a"}, tmp_path)[0]["name"] == "c"


def test_the_jobs_file_is_valid_and_only_the_release_step_may_publish():
    jobs = q.load_jobs()
    assert jobs and all(s["done"]["file"] and s["run"] for j in jobs for s in j["steps"])
    assert not any(w in s["run"] for j in jobs for s in j["steps"] for w in ("upload", "push", "hf "))
    assert all(j["name"].startswith("release") == ("release.py" in s["run"]) for j in jobs for s in j["steps"])
    assert all(j["needs"] == ["bench" + j["name"][7:]] for j in jobs if j["name"].startswith("release"))      # never before the tests
