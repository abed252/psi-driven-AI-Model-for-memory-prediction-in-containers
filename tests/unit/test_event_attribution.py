"""OOM evidence parsing and attribution (D29), on recorded kernel/docker lines."""

import json

import pytest

from psi_memory.events import attribution as attr

TARGET = "system.slice/docker-7ff55f2b.scope"
OTHER = "system.slice/docker-aaaa1111.scope"
OOM_KILL = ("oom-kill:constraint=CONSTRAINT_MEMCG,nodemask=(null),cpuset=docker-7ff55f2b.scope,"
            "mems_allowed=0,oom_memcg=/system.slice/docker-7ff55f2b.scope,"
            "task_memcg=/system.slice/docker-7ff55f2b.scope,task=python,pid=75291,uid=0")
KILLED = ("Memory cgroup out of memory: Killed process 75291 (python) total-vm:75704kB, "
          "anon-rss:64816kB, file-rss:4700kB, shmem-rss:0kB, UID:0 pgtables:180kB "
          "oom_score_adj:0")
GLOBAL_KILL = ("oom-kill:constraint=CONSTRAINT_NONE,nodemask=(null),cpuset=/,mems_allowed=0,"
               "global_oom,task_memcg=/system.slice/docker-aaaa1111.scope,task=hog,pid=9,uid=0")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def sampler_event(mono, kills=(0, 1), ooms=(0, 1)):
    changed = {"events_local.oom_kill": list(kills)}
    if ooms:
        changed["events_local.oom"] = list(ooms)
    return {"type": "event", "mono": mono, "wall": 0, "changed": changed}


def test_parse_oom_kill_line():
    fields = attr.parse_oom_kill_line(OOM_KILL)
    assert fields["constraint"] == "CONSTRAINT_MEMCG"
    assert fields["oom_memcg"] == "/" + TARGET
    assert fields["pid"] == "75291"
    assert attr.parse_oom_kill_line("unrelated message") is None


def test_parse_killed_process():
    info = attr.parse_killed_process(KILLED)
    assert info == {"pid": 75291, "comm": "python", "memcg": True}


def test_three_channels_give_one_confirmed_target_event(tmp_path):
    write_jsonl(tmp_path / "events.jsonl", [sampler_event(100.05)])
    write_jsonl(tmp_path / "kmsg.jsonl", [
        {"type": "kmsg", "mono": 100.01, "msg": OOM_KILL},
        {"type": "kmsg", "mono": 100.01, "msg": KILLED},
    ])
    write_jsonl(tmp_path / "docker_events.jsonl", [
        {"Action": "oom", "timeNano": int(999.9e9), "recv_wall": 1000.0, "recv_mono": 100.2},
        {"Action": "die", "timeNano": int(1001e9), "recv_wall": 1001.0, "recv_mono": 101.0},
    ])
    result = attr.attribute_run(tmp_path, TARGET)
    assert len(result["events"]) == 1
    event = result["events"][0]
    assert event["attribution"] == "memcg_target"
    assert event["confirmed"] is True
    assert event["sources"] == ["docker", "kernel", "sampler"]
    assert event["t_mono"] == pytest.approx(100.01)   # kernel time preferred
    assert event["victim_pid"] == 75291 and event["victim_comm"] == "python"
    assert result["n_confirmed_target"] == 1
    assert result["invalid_reason"] is None


def test_single_channel_event_is_unconfirmed_and_invalidates(tmp_path):
    write_jsonl(tmp_path / "events.jsonl", [sampler_event(50.0)])
    result = attr.attribute_run(tmp_path, TARGET)
    assert result["events"][0]["confirmed"] is False
    assert result["n_confirmed_target"] == 0
    assert result["invalid_reason"] == "unconfirmed_event"


def test_separate_kills_are_separate_events(tmp_path):
    write_jsonl(tmp_path / "events.jsonl", [
        sampler_event(10.0), sampler_event(70.0, kills=(1, 2), ooms=(1, 2))])
    write_jsonl(tmp_path / "kmsg.jsonl", [
        {"mono": 9.95, "msg": OOM_KILL}, {"mono": 69.9, "msg": OOM_KILL}])
    result = attr.attribute_run(tmp_path, TARGET)
    assert [round(e["t_mono"]) for e in result["events"]] == [10, 70]
    assert result["n_confirmed_target"] == 2


def test_global_oom_anywhere_invalidates_run(tmp_path):
    write_jsonl(tmp_path / "kmsg.jsonl", [{"mono": 5.0, "msg": GLOBAL_KILL}])
    result = attr.attribute_run(tmp_path, TARGET)
    assert result["global_oom_kills"] == 1
    assert result["invalid_reason"] == "global_oom"
    assert result["events"] == []          # victim was not in the target


def test_parent_limit_oom_is_not_a_target_event(tmp_path):
    parent_kill = OOM_KILL.replace("oom_memcg=/system.slice/docker-7ff55f2b.scope",
                                   "oom_memcg=/psi.slice")
    write_jsonl(tmp_path / "events.jsonl", [sampler_event(20.0, ooms=None)])
    write_jsonl(tmp_path / "kmsg.jsonl", [{"mono": 20.0, "msg": parent_kill}])
    result = attr.attribute_run(tmp_path, TARGET)
    assert result["events"][0]["attribution"] == "memcg_parent"
    assert result["n_confirmed_target"] == 0


def test_kills_in_other_containers_are_ignored(tmp_path):
    other = OOM_KILL.replace("7ff55f2b", "aaaa1111")
    write_jsonl(tmp_path / "kmsg.jsonl", [{"mono": 3.0, "msg": other}])
    result = attr.attribute_run(tmp_path, TARGET)
    assert result["events"] == [] and result["invalid_reason"] is None


def test_max_counter_alone_is_never_an_oom(tmp_path):
    write_jsonl(tmp_path / "events.jsonl", [
        {"type": "event", "mono": 1.0, "changed": {"events_local.max": [0, 500]}}])
    assert attr.attribute_run(tmp_path, TARGET)["events"] == []


def test_1hz_fallback_for_runs_without_event_stream(tmp_path):
    write_jsonl(tmp_path / "samples.jsonl", [
        {"type": "sample", "mono": 1.0, "events": {"oom": 0, "oom_kill": 0}},
        {"type": "sample", "mono": 2.0, "events": {"oom": 1, "oom_kill": 1}},
    ])
    write_jsonl(tmp_path / "kmsg.jsonl", [{"mono": 1.6, "msg": OOM_KILL}])
    result = attr.attribute_run(tmp_path, TARGET)
    assert result["n_confirmed_target"] == 1


@pytest.mark.parametrize("max_series, n_oom, expected", [
    ([0] * 60, 0, "normal"),
    (list(range(60)), 0, "pressure"),
    (list(range(10)) + [10] * 50, 0, "normal"),   # only 9 seconds of growth
    (list(range(60)), 1, "oom"),
])
def test_observed_class(max_series, n_oom, expected):
    samples = [{"type": "sample", "events_local": {"max": v}} for v in max_series]
    assert attr.observed_class(samples, n_oom)["observed_class"] == expected


def test_app_oom_messages_counted():
    log = "x\n(error) OOM command not allowed when used memory > 'maxmemory'.\n"
    assert attr.count_app_oom("redis", log) == 1
    assert attr.count_app_oom("postgres", "ERROR:  out of memory\n") == 1
    assert attr.count_app_oom(None, log) == 0
