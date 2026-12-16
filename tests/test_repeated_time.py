"""A hot start that reaches a time already in the archive replaces that instant (decided 2026-12-16).

A reader never sees two instants at one time; the archive says it replaced one, in ``replaced_instants``
(``[{time, count}]``, the number of earlier instants discarded at that time). Times compare exactly.
"""
import pytest

from ymf.archive import (YmfArchiveError, add_instant, append_step, canonicalize_approximation,
                         collapse_repeated_times, new_domain, read_ymf, space_names, validate_approximation,
                         write_ymf)
from ymf.xdmf import write_xdmf

from test_nesting import collection, grid_at


def space(name, t, tag):
    g = grid_at(name, t)
    g["attributes"][0]["data_item"]["data"] = tag
    return {k: g[k] for k in ("topology", "geometry", "attributes")}


def instant(t, tag, names=("A",)):
    return {"time": t, "spaces": {n: space(n, t, tag) for n in names}}


def tags(domain):
    return [(i["time"], i["spaces"]["A"]["attributes"][0]["data_item"]["data"]) for i in domain["times"]]


def test_collapse_keeps_the_place_of_the_replaced_instant_and_counts():
    times, replaced = collapse_repeated_times([instant(0.0, "a"), instant(1.0, "b"), instant(2.0, "c"),
                                               instant(1.0, "B"), instant(1.0, "BB")])
    assert [(i["time"], i["spaces"]["A"]["attributes"][0]["data_item"]["data"]) for i in times] == \
        [(0.0, "a"), (1.0, "BB"), (2.0, "c")]
    assert replaced == [{"time": 1.0, "count": 2}]


def test_add_instant_at_the_last_time_replaces_it_and_records_it():
    d = new_domain()
    add_instant(d, 0.0, instant(0.0, "a")["spaces"])
    add_instant(d, 1.0, instant(1.0, "b")["spaces"])
    add_instant(d, 1.0, instant(1.0, "B")["spaces"])
    assert tags(d) == [(0.0, "a"), (1.0, "B")]
    assert d["replaced_instants"] == [{"time": 1.0, "count": 1}]


def test_a_stream_with_a_repeated_time_reads_as_one_instant_each(tmp_path):
    path = tmp_path / "run.ymf"
    write_ymf(new_domain(), path)
    for t, tag in ((0.0, "a"), (1.0, "b"), (2.0, "c"), (1.0, "B"), (2.0, "C")):
        append_step(path, instant(t, tag))
    domain, _ = read_ymf(path)
    assert tags(domain) == [(0.0, "a"), (1.0, "B"), (2.0, "C")]
    assert domain["replaced_instants"] == [{"time": 1.0, "count": 1}, {"time": 2.0, "count": 1}]
    # what the reader returns is writable, and says the same after the round trip
    write_ymf(domain, tmp_path / "again.ymf")
    again, _ = read_ymf(tmp_path / "again.ymf")
    assert again == canonicalize_approximation(domain)


def test_the_replacement_is_the_whole_instant(tmp_path):
    path = tmp_path / "run.ymf"
    write_ymf(new_domain(), path)
    append_step(path, instant(1.0, "b", ("A", "B")))
    append_step(path, instant(1.0, "B", ("A",)))
    domain, _ = read_ymf(path)
    assert space_names(domain) == ["A"]


def test_a_format_1_repeat_is_replaced_too():
    domain = {"time_collections": [collection("A", [0.0, 1.0, 1.0]), collection("B", [0.0, 1.0, 1.0])]}
    c = canonicalize_approximation(domain)
    assert [i["time"] for i in c["times"]] == [0.0, 1.0]
    assert c["replaced_instants"] == [{"time": 1.0, "count": 1}]


def test_xmf_of_a_stream_with_a_repeated_time_has_one_grid_per_time(tmp_path):
    from ymf.xdmf import read_xdmf
    path = tmp_path / "run.ymf"
    write_ymf(new_domain(), path)
    for t, tag in ((0.0, "a"), (1.0, "b"), (1.0, "B")):
        append_step(path, instant(t, tag))
    domain, _ = read_ymf(path)
    write_xdmf(domain, tmp_path / "r.xmf")
    parsed, _ = read_xdmf(tmp_path / "r.xmf")
    assert tags(parsed) == [(0.0, "a"), (1.0, "B")]


def test_close_but_unequal_times_are_two_instants():
    times, replaced = collapse_repeated_times([instant(0.1 + 0.2, "a"), instant(0.3, "b")])
    assert len(times) == 2 and replaced == []


def test_validate_refuses_two_instants_at_one_time():
    with pytest.raises(YmfArchiveError, match="one instant per time"):
        validate_approximation({"times": [instant(1.0, "a"), instant(0.0, "b"), instant(1.0, "c")]})


@pytest.mark.parametrize("bad", [[{"time": 1.0}], [{"time": 1.0, "count": 0}], {"time": 1.0, "count": 1}])
def test_replaced_instants_is_checked(bad):
    with pytest.raises(YmfArchiveError, match="replaced_instants"):
        canonicalize_approximation({"times": [instant(0.0, "a")], "replaced_instants": bad})
