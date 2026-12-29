"""Accelerator backend detection and parsers (hermetic: no vendor CLI is executed).

Only NVIDIA runs on real hardware; every other backend is pinned here by feeding
recorded/documented CLI output through its parser.
"""

import pytest

from hiker.gpu_runner import accel as A


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(A.ACCEL_ENV, raising=False)
    A.reset_cache()
    yield
    A.reset_cache()


# ---- NVIDIA ----

NV_GPUS = "0, 182625, 0, 183359, 0\n1, 100000, 83359, 183359, 97\n"
NV_UUIDS = ("0, GPU-6bf7a7ff-5bc6-b6ec-a44a-fa0d5b064345\n"
            "1, GPU-ede8b718-1c33-c2b0-b1fd-326f72804cce\n")
NV_PROCS = "GPU-ede8b718-1c33-c2b0-b1fd-326f72804cce, 4242\n"


def test_nvidia_parse_query_counts_processes():
    cards = A.NvidiaBackend.parse_query(NV_GPUS, NV_UUIDS, NV_PROCS)
    assert [c.index for c in cards] == [0, 1]
    assert cards[0].mem_free_mb == 182625 and not cards[0].occupied
    assert cards[1].n_procs == 1 and cards[1].util_pct == 97 and cards[1].occupied


def test_nvidia_parse_query_skips_garbage():
    assert A.NvidiaBackend.parse_query("garbage\n1, x, 2, 3, 4\n") == []


def test_nvidia_parse_describe():
    m = A.NvidiaBackend.parse_describe("NVIDIA Test GPU, 10.0, 183359\n" * 2)
    assert (m.name, m.arch, m.mem_gb, m.count) == ("NVIDIA Test GPU", "SM100", 179, 2)
    assert A.NvidiaBackend.parse_describe("") is None


def test_nvidia_container_and_host_env():
    b = A.NvidiaBackend()
    assert b.docker_device_args(3) == ["--gpus", "device=3"]
    assert b.container_env(3) == {"CUDA_VISIBLE_DEVICES": "0"}
    assert b.host_env(3) == {"CUDA_VISIBLE_DEVICES": "3"}
    assert b.verified


# ---- Iluvatar CoreX (ixsmi, recorded BI-V150 + TG-V300 layouts) ----

IX_BI150_GPUS = "0, 32702, 66, 32768, 0\n15, 16504, 16264, 32768, 0\n"
IX_BI150_UUIDS = (
    "0, GPU-ca2cc9a6-c127-5190-91fd-79f0eeac12e6\n"
    "15, GPU-67c17b64-a5ac-5691-9988-d881f3d2fe43\n"
)
IX_BI150_PROCS = "GPU-67c17b64-a5ac-5691-9988-d881f3d2fe43, 4187928\n"


def test_iluvatar_parse_query_and_describe():
    cards = A.IluvatarBackend.parse_query(IX_BI150_GPUS, IX_BI150_UUIDS, IX_BI150_PROCS)
    assert [(c.index, c.mem_free_mb, c.mem_used_mb, c.mem_total_mb, c.n_procs) for c in cards] == [
        (0, 32702, 66, 32768, 0),
        (15, 16504, 16264, 32768, 1),
    ]
    assert not cards[0].occupied and cards[1].occupied

    m_bi = A.IluvatarBackend.parse_describe("Iluvatar BI-V150, 32768\n" * 16)
    assert (m_bi.name, m_bi.arch, m_bi.mem_gb, m_bi.count) == (
        "Iluvatar BI-V150", "ivcore11", 32, 16)

    m_tg = A.IluvatarBackend.parse_describe("Iluvatar TG-V300 OAM, 73728\n" * 10)
    assert (m_tg.name, m_tg.arch, m_tg.mem_gb, m_tg.count) == (
        "Iluvatar TG-V300 OAM", "ivcore30", 72, 10)
    assert A.IluvatarBackend.parse_describe("") is None


def test_iluvatar_missing_lib_dirs(tmp_path, monkeypatch):
    bindir = tmp_path / "corex" / "bin"
    libdir = tmp_path / "corex" / "lib64"
    bindir.mkdir(parents=True)
    libdir.mkdir(parents=True)
    ixsmi = bindir / "ixsmi"
    ixsmi.write_text("#!/bin/sh\n")
    (libdir / "libixml.so").write_text("")
    b = A.IluvatarBackend()
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    assert b._missing_lib_dirs(str(ixsmi)) == [str(libdir)]
    monkeypatch.setenv("LD_LIBRARY_PATH", str(libdir))
    assert b._missing_lib_dirs(str(ixsmi)) == []


@pytest.mark.parametrize("name,expected", [
    ("Iluvatar BI-V150", "ivcore11"),
    ("Iluvatar BI-V150S-C16", "ivcore11"),
    ("Iluvatar MR-V100-C8", "ivcore11"),
    ("Iluvatar TG-V200 OAM", "ivcore20"),
    ("Iluvatar TG-V300 OAM", "ivcore30"),
    ("Iluvatar TG-V300 PCIe", "ivcore30"),
    ("Iluvatar ZN-V300 OAM", "ivcore30"),
    ("Iluvatar MR-V300", "ivcore30"),
    ("Iluvatar Future-999", "ILUVATAR"),
])
def test_iluvatar_infer_arch(name, expected):
    assert A.IluvatarBackend.infer_arch(name) == expected


def test_iluvatar_container_and_host_env():
    b = A.IluvatarBackend()
    assert b.docker_device_args(2) == ["--device", "/dev/iluvatar2", "-e", "CUDA_VISIBLE_DEVICES=2"]
    assert b.container_env(2) == {"CUDA_VISIBLE_DEVICES": "0"}
    assert b.host_env(2) == {"CUDA_VISIBLE_DEVICES": "2"}
    assert b.verified


# ---- Huawei Ascend (npu-smi info, documented layout) ----

NPU_INFO = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc2                 Version: 23.0.rc2                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 93.4        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          3381 / 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 300.1       45                0    / 0             |
| 0                         | 0000:C2:00.0  | 87          0    / 0          60000 / 65536        |
+===========================+===============+====================================================+
"""


def test_ascend_parse_info():
    cards = A.AscendBackend.parse_info(NPU_INFO)
    assert [(c.index, c.mem_used_mb, c.mem_total_mb, c.util_pct) for c in cards] == [
        (0, 3381, 65536, 0), (1, 60000, 65536, 87)]
    m = A.AscendBackend.parse_model(NPU_INFO)
    assert (m.name, m.arch, m.mem_gb, m.count) == ("Ascend 910B3", "Ascend910B3", 64, 2)
    assert A.AscendBackend.parse_model("") is None


def test_ascend_docker_args_expose_one_npu():
    b = A.AscendBackend()
    args = b.docker_device_args(1)
    assert "/dev/davinci1" in args and "/dev/davinci0" not in args
    assert "ASCEND_VISIBLE_DEVICES=1" in args
    assert b.container_env(1) == {"ASCEND_RT_VISIBLE_DEVICES": "0"}


# ---- Hygon DCU (hy-smi, rocm-smi compatible CSV) ----

HY_CSV = """\
device,GPU use (%),VRAM Total Memory (B),VRAM Total Used Memory (B)
card0,12,68702699520,1073741824
card1,0,68702699520,0
"""


def test_hygon_parse_csv():
    cards = A.HygonDcuBackend.parse_csv(HY_CSV)
    assert [(c.index, c.util_pct, c.mem_used_mb, c.mem_total_mb) for c in cards] == [
        (0, 12, 1024, 65520), (1, 0, 0, 65520)]
    assert A.HygonDcuBackend.parse_csv("") == []
    assert A.HygonDcuBackend.parse_csv("foo,bar\n1,2\n") == []   # unknown header


def test_hygon_docker_args():
    args = A.HygonDcuBackend().docker_device_args(1)
    assert "/dev/kfd" in args and "HIP_VISIBLE_DEVICES=1" in args


# ---- Moore Threads / MetaX (nvidia-smi-like tables) ----

GMI_TABLE = """\
+-----------------------------------------------------------------------------+
| GPU  Name               | Bus-Id           | Memory-Usage      | GPU-Util   |
|=============================================================================|
| 0    MTT S4000          | 00000000:4f:00.0 | 1024MiB / 49152MiB | 3%        |
| 1    MTT S4000          | 00000000:50:00.0 | 0MiB / 49152MiB    | 0%        |
+-----------------------------------------------------------------------------+
"""


@pytest.mark.parametrize("cls", [A.MooreThreadsBackend, A.MetaxBackend])
def test_gmi_table_parsers(cls):
    cards = cls.parse_table(GMI_TABLE)
    assert [(c.index, c.mem_used_mb, c.mem_total_mb, c.util_pct) for c in cards] == [
        (0, 1024, 49152, 3), (1, 0, 49152, 0)]
    assert cls.parse_names(GMI_TABLE) == ["MTT S4000", "MTT S4000"]


def test_moore_and_metax_docker_args():
    assert "MTHREADS_VISIBLE_DEVICES=2" in A.MooreThreadsBackend().docker_device_args(2)
    assert "/dev/dri/card2" in A.MetaxBackend().docker_device_args(2)


# ---- describe() / query() go through _run, never raise ----

@pytest.mark.parametrize("cls", list(A.BACKENDS.values()))
def test_backends_survive_missing_cli(cls, monkeypatch):
    monkeypatch.setattr(A, "_run", lambda cmd, timeout=30: "")
    b = cls()
    assert b.query() == []
    assert b.describe() is None
    assert b.docker_device_args(0)          # always yields some device flags
    assert not b.verified or cls in (A.NvidiaBackend, A.IluvatarBackend)


def test_describe_via_run(monkeypatch):
    monkeypatch.setattr(A, "_run", lambda cmd, timeout=30: NPU_INFO)
    assert A.AscendBackend().describe().name == "Ascend 910B3"
    monkeypatch.setattr(A, "_run", lambda cmd, timeout=30: "Iluvatar TG-V300 PCIe, 147456\n" * 4)
    m_ix = A.IluvatarBackend().describe()
    assert (m_ix.name, m_ix.arch, m_ix.mem_gb, m_ix.count) == (
        "Iluvatar TG-V300 PCIe", "ivcore30", 144, 4)
    monkeypatch.setattr(A, "_run", lambda cmd, timeout=30: GMI_TABLE)
    assert A.MetaxBackend().describe().count == 2
    outs = {"--showproductname": "Card series: Hygon K100\n"}
    monkeypatch.setattr(A, "_run", lambda cmd, timeout=30: outs.get(cmd[1], HY_CSV))
    m = A.HygonDcuBackend().describe()
    assert (m.name, m.count, m.arch) == ("Hygon K100", 2, "HYGON")


def test_run_never_raises():
    assert A._run(["/nonexistent/definitely-not-a-cli"]) == ""


# ---- detection ----

def _only(monkeypatch, present: str, cards: int = 1):
    """Pretend only `present`'s CLI exists and reports `cards` cards."""
    monkeypatch.setattr(A.shutil, "which",
                        lambda c: "/usr/bin/" + c if c == A.BACKENDS[present].cli else None)
    for cls in A.BACKENDS.values():
        monkeypatch.setattr(cls, "query",
                            lambda self, n=cards: [A.CardInfo(i, 1, 0, 1, 0) for i in range(n)])


@pytest.mark.parametrize("name", sorted(A.BACKENDS))
def test_detect_picks_backend_whose_cli_is_present(monkeypatch, name):
    _only(monkeypatch, name)
    assert A.detect().name == name
    assert A.detect() is A.detect()          # cached


def test_detect_skips_cli_with_no_cards_and_falls_back_to_nvidia(monkeypatch):
    _only(monkeypatch, "ascend", cards=0)
    assert A.detect(refresh=True).name == "nvidia"


def test_detect_env_override(monkeypatch):
    _only(monkeypatch, "nvidia")
    monkeypatch.setenv(A.ACCEL_ENV, "iluvatar")
    assert A.detect(refresh=True).name == "iluvatar"
    monkeypatch.setenv(A.ACCEL_ENV, "metax")
    assert A.detect(refresh=True).name == "metax"
    monkeypatch.setenv(A.ACCEL_ENV, "tpu")
    with pytest.raises(ValueError, match="unknown backend"):
        A.detect(refresh=True)
