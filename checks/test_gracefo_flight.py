"""작은 압축 파일과 시험용 처리기로 실측 준비·등록 경로를 검사한다."""

from contextlib import ExitStack, closing
from hashlib import md5, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from checks.batch_fixtures import isolated_layout, serve
from checks.gracefo_flight_e2e import API, compare_npz
from checks.test_gracefo_import import fixed_extract, reviewed_fixture
from stage2_web import gracefo_flight_data as data
from stage2_web.runs import RunStore


PROJECT = Path(__file__).resolve().parents[1]
PRIVATE_COLUMN = "never-retain-fourth-field"
QUALITY = "a_one_camera"
DATES = [f"2019-01-{day:02}" for day in range(1, 18)]
BLOCKS = {"TRAIN": DATES[:8], "VAL": DATES[9:12], "TEST": DATES[13:17]}
LIMITS = dict(window_seconds=5400, history_seconds=64, max_gyro_gap_s=.2, wrap_candidate_deg=1000,
              wrap_width_deg={"1": 11514.155876, "3": 11501.774678},
              wrap_width_source="TRAIN·VAL 되감김 16건에서 이웃 각속도로 추정, 2026-12-09",
              wrap_rate_tolerance_deg_s=.01, imu_fraction_overflow_policy="next_second", gyro_time_flag_bad=True,
              mag_flag_must_be_zero=True, max_gyro_rate_deg_s=1, reference_gyro_rate_deg_s=.2,
              mag_saturation_candidate_mA=109.9, current_step_mA=10)
COEFFICIENTS = dict(
    threads=4, survey_config_filename="survey_config.json", expected_train_pairs=127,
    stolle_time_shift_s={"C": .95, "D": .73}, shift_scan_s=dict(start=-2., stop=2., step=.05),
    dip_lat_limit_deg=50., mag_sample_s=1., gyro_sample_s=.125, gyro_one_second_s=1., allan_max_s=2048,
    gyro_bias_allan_factor=.664, gyro_abs_quantile=.99, gyro_signed_quantiles=[.005, .995], moving_average_s=300,
    field=dict(core_nmax=20, static_nmax=110, grid_padding_s=3, validation_count=5000, validation_seed=42170,
               interpolation_warn_nT=.05, frame_max_position_m=100, frame_max_direction_rad=.00001,
               model_chunk_size=1024, dipole_epoch_utc="2019-01-01", gps_epoch_tai="2000-01-01T12:00:19",
               mjd2000_origin=51544.))


def options():
    dates = dict.fromkeys(DATES, "omit")
    for split, days in BLOCKS.items():
        dates.update(dict.fromkeys(days, "VALID" if split == "VAL" else split))
    return dict(window_seconds=5400, history_seconds=64, max_gyro_gap_s=.2, quality=QUALITY, same_time=True,
                placement="earliest", dates=dates, test_saturation="keep")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def archive(folder, date, *, bad_md5=False, unsafe=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"gracefo_1B_{date}_RL04.ascii.noLRI.tgz"
    products = {f"{kind}_{date}_{sat}_04.txt": f"{kind} {date} {sat}\n".encode("ascii")
                for kind in ("SCA1B", "IMU1B", "MAG1B", "GNI1B", "GNV1B") for sat in ("C", "D")}
    lines = []
    for index, (name, content) in enumerate(products.items()):
        digest = "0" * 32 if index == 0 and bad_md5 else md5(content, usedforsecurity=False).hexdigest()
        lines.append(f"{digest}  {name}\n")
    products["checksum"] = "".join(lines).encode("ascii")
    with tarfile.open(path, "w:gz") as writer:
        for name, content in products.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            writer.addfile(info, BytesIO(content))
        if unsafe:
            writer.addfile(unsafe)
    return path


def sample_windows(split="TEST"):
    pairs = []
    for index, name in enumerate(("TRAIN", split, split), 1):
        core = dict(split=name, variant=QUALITY, t0_gps=index * 5400, t1_gps=(index + 1) * 5400)
        pair = dict(core, window_id=f"BOTH-{name}-{index}")
        for sat in ("C", "D"):
            pair[sat] = dict(core, satellite=sat, window_id=f"{sat}-{name}-{index}",
                             quality={"has_torquer_saturation": sat == "D" and index < 3})
        pairs.append(pair)
    return pairs


def write_coefficients(folder):
    satellites = {}
    for key, rms in (("C", 58.34068384521848), ("D", 61.712792379363165)):
        mag = dict(o_nT=[1, 2, 3], A=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   C_nT_per_mA=[[0] * 6 for _ in range(3)], all=dict(vector_rms_nT=rms, rms_nT=[20, 30, 40]))
        density = {k: dict(deg_per_sqrt_h=[.001, .002, .003]) for k in
                   ("native_sample_std_times_sqrt_mean_dt", "native_allan_1s_times_sqrt_tau",
                    "weighted_allan_1s_times_sqrt_tau")}
        satellites[key] = dict(mag={"models": {"affine_torquer6": mag}}, gyro={"white_noise_density": density})
    save(folder / "coeff_result.json", {"split": "TRAIN", "satellites": satellites})


class FlightDataTests(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(isolated_layout()).state.parent
        self.raw = self.root / "archives"
        self.prep = self.root / "준비"
        self.prep.mkdir()

    def source(self, listing=None):
        return data.validate_source(dict(archives=str(self.raw), sha_list=str(listing) if listing else "",
                                         python=sys.executable))

    def test_archive_inventory_privacy_and_extraction(self):
        first, second, _ = (archive(self.raw, day) for day in DATES[:3])
        digest = sha256(first.read_bytes()).hexdigest()
        listing = self.raw / "expected.txt"
        listing.write_text(f"{DATES[0]} {first.stat().st_size} {digest} {PRIVATE_COLUMN}\n"
                           f"{DATES[1]} {second.stat().st_size} {'0' * 64} {PRIVATE_COLUMN}\n", encoding="ascii")
        before = {p.name: p.read_bytes() for p in self.raw.iterdir()}
        source = self.source(listing)
        inspection = data.inspect_archives(source, lambda *args: None)
        self.assertEqual(inspection["sha_list_sha256"], sha256(listing.read_bytes()).hexdigest())
        self.assertNotIn(PRIVATE_COLUMN, json.dumps(inspection))
        rows = {r["date"]: r for r in inspection["dates"]}
        self.assertEqual([rows[d]["match"] for d in DATES[:3]], ["일치", "불일치", "목록에 없음"])
        self.assertEqual([rows[d]["accepted"] for d in DATES[:3]], [True, False, False])
        self.assertEqual((rows[DATES[0]]["size"], rows[DATES[0]]["sha256"]), (first.stat().st_size, digest))
        data.extract_archives(self.prep, source, inspection, lambda *args: None)
        self.assertEqual((self.prep / "extracted_days" / DATES[0]).read_text(), digest)
        for group, count in (("l1b", 8), ("gnv", 2)):
            dest = self.prep / group / DATES[0]
            self.assertEqual(len(list(dest.glob("*.txt"))), count)
            self.assertTrue((dest / "checksum").is_file())
            for path in dest.glob("*.txt"):
                kind, day, sat, _ = path.name.split("_")
                self.assertEqual(path.read_bytes(), f"{kind} {day} {sat}\n".encode("ascii"))
            for date in DATES[1:3]:
                self.assertFalse((self.prep / group / date).exists())
        for path in self.prep.rglob("*"):
            if path.is_file():
                self.assertNotIn(PRIVATE_COLUMN.encode("ascii"), path.read_bytes())
        self.assertEqual({p.name: p.read_bytes() for p in self.raw.iterdir()}, before)
        no_list = data.inspect_archives(self.source(), lambda *args: None)
        self.assertEqual(no_list["sha_list_sha256"], "목록 없음")
        self.assertTrue(all(row["accepted"] for row in no_list["dates"]))

    def test_damaged_members_and_checksum_do_not_publish(self):
        for case in ("traversal", "absolute", "link", "md5"):
            with self.subTest(case=case):
                bad = None
                if case != "md5":
                    name = {"traversal": "../outside", "absolute": "/outside", "link": "link"}[case]
                    bad = tarfile.TarInfo(name)
                    if case == "link":
                        bad.type, bad.linkname = tarfile.SYMTYPE, "target"
                archive(self.raw, DATES[0], bad_md5=case == "md5", unsafe=bad)
                source = self.source()
                inspection = data.inspect_archives(source, lambda *args: None)
                with self.assertRaises((ValueError, OSError)):
                    data.extract_archives(self.prep, source, inspection, lambda *args: None)
                for group in ("l1b", "gnv"):
                    self.assertFalse((self.prep / group / DATES[0]).exists())
                self.assertFalse((self.prep / "outside").exists())

    def test_configs_include_every_fixed_value_in_v3_key_order(self):
        config = data.validate_survey(options(), DATES)
        self.assertEqual(json.dumps(config), json.dumps(dict(blocks=BLOCKS, limits=LIMITS)))
        self.assertEqual(json.dumps(data.coefficient_config(127)), json.dumps(COEFFICIENTS))
        self.assertEqual(data.coefficient_config(3), dict(COEFFICIENTS, expected_train_pairs=3))
        altered = options()
        altered["dates"][DATES[1]] = "omit"
        self.assertEqual(data.validate_survey(altered, DATES)["blocks"]["TRAIN"], [DATES[0], *DATES[2:8]])

    def test_output_link_does_not_write_to_archive_folder(self):
        path = archive(self.raw, DATES[0])
        before = path.read_bytes()
        source = self.source()
        inspection = data.inspect_archives(source)
        link = self.prep / "l1b"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.raw), str(link))
        else:
            link.symlink_to(self.raw, target_is_directory=True)
        with self.assertRaises(ValueError):
            data.extract_archives(self.prep, source, inspection)
        self.assertEqual(list(self.raw.iterdir()), [path])
        self.assertEqual(path.read_bytes(), before)

    def test_missing_selections_types_and_ranges(self):
        for field in options():
            with self.subTest(field=field):
                request = options()
                del request[field]
                with self.assertRaises(ValueError):
                    data.validate_survey(request, DATES)
        for field, value in (("window_seconds", 1.25), ("history_seconds", 0), ("history_seconds", True),
                             ("max_gyro_gap_s", float("inf")), ("max_gyro_gap_s", float("nan")),
                             ("quality", "unknown"), ("same_time", "yes"), ("test_saturation", ""),
                             ("dates", dict.fromkeys(DATES[:-1], "TRAIN")), ("dates", dict.fromkeys(DATES, "both"))):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                data.validate_survey({**options(), field: value}, DATES)
        for bad in (None, "", 0, True, -1., float("inf"), float("nan")):
            with self.subTest(arw=bad), self.assertRaises(ValueError):
                data.validate_arw(bad)
        self.raw.mkdir()
        text_file = self.prep / "sample.txt"
        text_file.write_text("fixture", encoding="ascii")
        for fields in (dict(archives="", python=sys.executable), dict(archives=str(self.raw), python=""),
                       dict(archives=sys.executable, python=sys.executable), dict(archives=str(self.raw), python=str(self.raw)),
                       dict(archives=str(self.raw), python=str(text_file))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                data.validate_source(fields)

    def test_selection_preserves_original_pair_bytes_and_screens_test_only(self):
        pairs = sample_windows()
        joint = self.prep / f"windows_{QUALITY}_both.json"
        joint.write_bytes(json.dumps(pairs, indent=4).encode("ascii") + b"\r\n")
        original = joint.read_bytes()
        flat = [p[sat] for p in pairs for sat in ("C", "D")]
        save(self.prep / f"windows_{QUALITY}.json", flat)
        selected = data.select_windows(self.prep, options())
        self.assertEqual(selected, dict(GF1=joint, GF2=joint))
        dropped = data.select_windows(self.prep, {**options(), "test_saturation": "drop"})
        self.assertEqual(dropped["GF1"], dropped["GF2"])
        self.assertEqual(json.loads(dropped["GF1"].read_bytes()), [pairs[0], pairs[2]])
        for policy in ("keep", "drop"):
            separate = data.select_windows(self.prep, {**options(), "same_time": False, "test_saturation": policy})
            for satellite, key in (("GF1", "C"), ("GF2", "D")):
                rows = json.loads(separate[satellite].read_bytes())
                expected = [p[key] for p in pairs if not (policy == "drop" and key == "D" and p is pairs[1])]
                self.assertEqual([row[key] for row in rows], expected)
                self.assertTrue(all(set(row) == {"window_id", "split", "variant", "t0_gps", "t1_gps", key}
                                    for row in rows))
        self.assertEqual(joint.read_bytes(), original)

    def test_summary_keeps_counts_and_omits_test_diagnostics(self):
        pairs = sample_windows()
        pairfile = self.prep / f"windows_{QUALITY}_both.json"
        save(pairfile, pairs)
        counters = dict(window_count=3, all_true_seconds=12200, used_seconds=10800, unused_true_seconds=1400,
                        causes={"mag": {"failed_seconds": 5}}, groups={"mag_bad": {"only_cause_seconds": 4}})
        per_sat = {"variants": {QUALITY: counters}, "diagnostics": {"private": "test-value"}}
        split = {"satellites": {"C": per_sat, "D": per_sat}, "both": {QUALITY: {"window_count": 2}}}
        save(self.prep / "summary.json", {"splits": {"TEST": split, "TRAIN": split},
                                        "warnings": [{"kind": "wrap_width_mismatch"}]})
        selected = data.select_windows(self.prep, options())
        result = data.survey_summary(self.prep, options(), selected)
        self.assertEqual(result["warnings"], [{"kind": "wrap_width_mismatch"}])
        self.assertNotIn("test-value", json.dumps(result))
        self.assertEqual({row["satellite"] for row in result["rows"]}, {"GF1", "GF2"})
        for row in result["rows"]:
            if row["split"] == "TEST":
                self.assertEqual(set(row), {"split", "satellite", "window_count", "candidate_count", "same_time_count"})
                self.assertEqual((row["window_count"], row["same_time_count"]), (2, 2))
            else:
                for key in ("used_seconds", "unused_true_seconds", "causes", "groups"):
                    self.assertEqual(row[key], counters[key])

    def test_noise_bits_and_field_rejection(self):
        write_coefficients(self.prep)
        table = data.coefficient_table(self.prep)
        noise = data.filter_noise(table, .0016)
        for sat, mag in (("GF1", .03368300952274374), ("GF2", .035629897292668807)):
            self.assertEqual(struct.pack("!dd", noise[sat]["gyro_rad_s"], noise[sat]["mag_uT"]),
                             struct.pack("!dd", 1.3164097594543306e-06, mag))
            self.assertEqual((noise[sat]["mag_source"], noise[sat]["gyro_source"]),
                             ("TRAIN 보정 후 잔차", "제조사 ARW 입력"))
        for name in ("CHAOS-7.18.mat", "RC_1997-2024_June24_v5.dat", "eopc04.1962-now"):
            (self.prep / name).write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "다릅니다"):
            data.field_hashes(self.prep)

    def test_array_comparator_detects_single_changed_bit(self):
        import numpy as np
        left = self.prep / "truth.npz"
        right = self.prep / "fixed.npz"
        np.savez(left, q=np.array([1., 0.]))
        np.savez_compressed(right, q=np.array([1., 0.]))
        self.assertEqual(compare_npz(left, right), 1)
        np.savez(right, q=np.array([1., -0.]))
        with self.assertRaisesRegex(ValueError, "바이트"):
            compare_npz(left, right)


def worker_script(path, fixture, flag, threads, extra=""):
    # 작은 파일의 복사만 처리한다. 격리 옵션, 스레드, cwd와 TEMP는 실제 하위 프로세스에서 확인한다.
    source = f"""from pathlib import Path
import os, shutil, sys, time
assert sys.flags.isolated and sys.dont_write_bytecode
assert Path.cwd() in (Path(os.environ['TEMP']).resolve(), *Path(os.environ['TEMP']).resolve().parents)
assert all(os.environ[k] == '{threads}' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
{extra}
destination = Path(sys.argv[sys.argv.index({flag!r}) + 1])
shutil.copytree({str(fixture)!r}, destination, dirs_exist_ok=True)
print('done', flush=True)
"""
    path.write_text(source, encoding="utf8")
    return path


def extraction_fixture(raw, survey_out):
    for satellite in ("GF1", "GF2"):
        fixed_extract(raw, satellite=satellite)
        window_list = reviewed_fixture(raw, satellite)
    combined = json.loads((raw / "extraction.json").read_bytes())
    combined["windows"] = {sat: {"TRAIN": 1, "VAL": 1} for sat in ("GF1", "GF2")}
    save(raw / "extraction.json", combined)
    survey_out.mkdir()
    joint = survey_out / f"windows_{QUALITY}_both.json"
    joint.write_bytes(window_list.read_bytes())
    variant = dict(window_count=1, all_true_seconds=73, used_seconds=70, unused_true_seconds=3,
                   causes={"gyro_gap": {"failed_seconds": 5, "only_cause_seconds": 3}}, groups={})
    splits = {s: dict(satellites={k: {"variants": {QUALITY: variant}} for k in ("C", "D")},
                      both={QUALITY: {"window_count": 1}}) for s in ("TRAIN", "VAL")}
    save(survey_out / "summary.json", {"splits": splits, "warnings": []})
    return joint


class FlightWorkflowTests(unittest.TestCase):
    def post(self, route, payload, expected=range(200, 300)):
        status, body = self.api.request("POST", route, payload)
        self.assertIn(status, expected, body)
        return body

    def poll(self, stage, expected, timeout=70, route=None):
        start = monotonic()
        while monotonic() - start < timeout:
            code, record = self.api.request("GET", route or self.route)
            self.assertEqual(code, 200)
            current = record["stages"][stage]
            if current["status"] == expected:
                return current
            if current["status"] not in ("running", "queued"):
                log = getattr(self, "log_dir", None)
                log = log / f"{stage}.log" if log else None
                tail = log.read_bytes()[-4000:].decode("utf-8", "replace") if log and log.is_file() else "없음"
                self.fail(f"{stage} 상태 {current} · {stage}.log 마지막 부분:\n{tail}")
            sleep(.03)
        self.fail(f"{stage}가 {expected} 상태에 도달하지 못했습니다.")

    def step(self, name, inputs=None, status="completed"):
        registered = self.post(f"{self.route}/{name}", inputs or {})
        self.assertEqual(registered["stages"][name]["status"], "queued")
        record = self.poll(name, status)
        if status == "completed":
            self.assertEqual(record["progress"], 100)
        return record

    def test_http_queue_retry_cancel_register_and_cli_compatibility(self):
        from srcs.configs.paths import storage_layout
        from stage2_web import gracefo_flight as flight
        from stage2_web.gracefo_jobs import register_measured

        with isolated_layout() as layout, ExitStack() as stack:
            root = layout.state.parent
            raw, survey, coeff = root / "extracted", root / "survey-files", root / "coeff-files"
            joint = extraction_fixture(raw, survey)
            write_coefficients(coeff)
            mode = root / "worker-mode"
            started = root / "worker-started"
            release = root / "release-child"
            escaped = root / "surviving-child"
            child = root / "child.py"
            child.write_text(
                f"from pathlib import Path\nimport time\nPath({str(started)!r}).touch()\n"
                f"for _ in range(1200):\n    if Path({str(release)!r}).exists():\n"
                f"        Path({str(escaped)!r}).touch()\n        break\n    time.sleep(.05)\n", encoding="utf-8")
            control = f"""
mode = Path({str(mode)!r}).read_text()
if mode == 'fail':
    sys.exit(7)
if mode == 'wait':
    import subprocess
    subprocess.Popen([sys.executable, '-I', '-B', {str(child)!r}])
    time.sleep(120)
"""
            for attr, name, fixture, flag, count, extra in (
                ("SURVEY_SCRIPT", "survey", survey, "--out-dir", 4, control),
                ("COEFF_SCRIPT", "coeff", coeff, "--out-dir", 4, ""),
                ("EXTRACT_SCRIPT", "extract", raw, "--output", 1, ""),
            ):
                script = worker_script(root / (name + ".py"), fixture, flag, count, extra)
                stack.enter_context(patch.object(flight, attr, script))
            field = root / "field"
            field.mkdir()
            field_hashes = {}
            for name in data.FIELD_HASHES:
                (field / name).write_bytes(name.encode("ascii"))
                field_hashes[name] = sha256(name.encode("ascii")).hexdigest()
            store = stack.enter_context(closing(RunStore(layout.runtime, layout=layout)))
            self.api = stack.enter_context(serve(store))
            self.post(API, {"name": ""}, [400])
            prep = self.post(API, {"name": "작은 실측 준비"})
            self.route = f"{API}/{prep['id']}"
            self.log_dir = layout.flight / prep["id"]
            self.assertEqual(prep["inputs"], {})
            self.assertIn(prep["id"], [row["id"] for row in self.api.request("GET", API)[1]["preparations"]])
            self.post(self.route + "/verify", {}, [400])
            self.post(self.route + "/extract", {}, [400])
            archives = root / "archives"
            listing = root / "listing"
            receipts = []
            for day in DATES[:2]:
                tgz = archive(archives, day)
                receipts.append(f"{day} {tgz.stat().st_size} {sha256(tgz.read_bytes()).hexdigest()} {PRIVATE_COLUMN}")
            listing.write_text("\n".join(receipts), encoding="ascii")
            validated = self.step("verify", dict(archives=str(archives), sha_list=str(listing), python=sys.executable))
            self.assertEqual(set(validated["result"]["versions"]), set(data.V3_VERSIONS))
            self.step("extract")
            survey_options = {**options(), "window_seconds": 70, "dates": {DATES[0]: "TRAIN", DATES[1]: "VALID"}}
            mode.write_text("fail")
            failure = self.step("survey", survey_options, "failed")
            self.assertRegex(failure["message"], "[가-힣]")
            self.assertIn("7", failure["message"], failure)
            mode.write_text("wait")
            self.post(self.route + "/survey", {})
            deadline = monotonic() + 35
            while not started.exists() and monotonic() < deadline:
                current = self.api.request("GET", self.route)[1]["stages"]["survey"]
                if current["status"] == "failed":
                    self.fail(f"{current['message']} · {(layout.flight / prep['id'] / 'survey.log').read_bytes()!r}")
                sleep(.05)
            self.assertTrue(started.exists(), (layout.flight / prep["id"] / "survey.log").read_bytes())
            self.assertEqual(self.poll("survey", "running")["status"], "running")
            other = self.post(API, {"name": "대기열 순서 확인"})
            other_route = f"{API}/{other['id']}"
            self.post(other_route + "/verify", dict(archives=str(archives), sha_list=str(listing), python=sys.executable))
            self.assertEqual(self.api.request("GET", other_route)[1]["stages"]["verify"]["status"], "queued")
            self.post(self.route + "/cancel", {})
            self.poll("survey", "cancelled")
            release.touch()
            self.poll("verify", "completed", route=other_route)
            mode.write_text("success")
            result = self.step("survey")["result"]
            self.assertEqual(result["windows"]["GF1"]["sha256"], sha256(joint.read_bytes()).hexdigest())
            settings = layout.flight / prep["id"]
            survey_config = json.loads((settings / "survey_config.json").read_bytes())
            self.assertEqual(list(survey_config), ["blocks", "limits"])
            self.assertEqual(json.dumps(survey_config["limits"]), json.dumps(dict(LIMITS, window_seconds=70)))
            mismatch = self.step("field", {"field_inputs": str(field)}, "failed")
            self.assertEqual(mismatch["result"]["hashes"], field_hashes)
            self.assertIn("다릅니다", mismatch["message"])
            stack.enter_context(patch.object(data, "FIELD_HASHES", field_hashes))
            self.step("field")
            self.step("coeff")
            self.assertEqual(json.dumps(json.loads((settings / "coeff_config.json").read_bytes())),
                             json.dumps(dict(COEFFICIENTS, expected_train_pairs=1)))
            self.assertFalse(escaped.exists(), "취소된 처리 Python의 자식 프로세스가 살아 있습니다.")
            self.post(self.route + "/register", {}, [400])
            with patch.object(store._queue, "put", wraps=store._queue.put) as queued:
                published = self.step("register", {"arw": .0016})["result"]["jobs"]
            self.assertTrue(any(call.args[0][:2] == (prep["id"], "register") for call in queued.call_args_list))
            self.assertEqual(set(published), {"GF1", "GF2"})
            for satellite, key in published.items():
                directory = layout.jobs / key
                self.assertEqual(store.get(key)["status"], "done")
                dataset = directory / "data/stage3"
                doc = json.loads((dataset / "manifest.json").read_bytes())
                self.assertIn("flight_preparation", doc)
                self.assertEqual(doc["flight_preparation"]["name"], "작은 실측 준비")
                self.assertEqual(doc["name"], f"GRACE-FO 실측 {satellite} (2019-01, 70 s)")
                cli = root / ("cli-" + satellite)
                noise_path = root / (satellite + "-noise.json")
                save(noise_path, doc["profile_sigmas"][f"GRACE-FO-{satellite}"])
                cli_process = subprocess.run([sys.executable, "-B", "-m", "srcs.datasets.gracefo_import", str(raw),
                                              str(cli), "--satellite", satellite, "--window-list", str(joint),
                                              "--filter-noise", str(noise_path)], cwd=PROJECT, capture_output=True,
                                             encoding="utf8", errors="replace", timeout=60)
                self.assertEqual(cli_process.returncode, 0, cli_process.stderr)
                cli_doc = json.loads((cli / "manifest.json").read_bytes())
                self.assertNotIn("flight_preparation", cli_doc)
                self.assertEqual({k: v for k, v in doc.items() if k != "flight_preparation"}, cli_doc)
                for name in ("split_lock.json", "protocol.json"):
                    self.assertEqual((dataset / name).read_bytes(), (cli / name).read_bytes())
                for npz in cli.glob("windows/*/*.npz"):
                    compare_npz(npz, dataset / npz.relative_to(cli))
                offline_layout = storage_layout(root / "offline/runtime", state=root / "offline")
                offline = offline_layout.jobs / register_measured(cli, offline_layout)
                self.assertEqual({p.relative_to(directory) for p in directory.rglob("*")},
                                 {p.relative_to(offline) for p in offline.rglob("*")})
            unchanged = self.post(self.route + "/register", {"arw": .0016})
            self.assertEqual(unchanged["stages"]["register"]["result"]["jobs"], published)
            for path in layout.flight.rglob("*"):
                if path.is_file():
                    self.assertNotIn(PRIVATE_COLUMN.encode("ascii"), path.read_bytes())
            changed = self.post(self.route + "/inputs", {"history_seconds": 65})
            for stage in ("survey", "coeff", "register"):
                self.assertEqual(changed["stages"][stage]["status"], "stale")
            self.post(self.route + "/register", {}, [400])

    def test_reopening_an_incomplete_preparation_marks_it_interrupted(self):
        with isolated_layout() as layout:
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                prep = store.flight.create("다시 열기")
                path = layout.flight / prep["id"] / "preparation.json"
                prep["stages"]["verify"].update(status="running", progress=32)
                save(path, prep)
            with closing(RunStore(layout.runtime, layout=layout)) as store:
                restored = store.flight.get(prep["id"])
                self.assertEqual(restored["stages"]["verify"]["status"], "interrupted")

    def test_second_publication_failure_is_recovered_as_one_pair(self):
        from stage2_web import jobs

        ids = {"GF1": "a" * 32, "GF2": "b" * 32}
        with isolated_layout() as layout:
            with closing(RunStore(layout.runtime, start=False, layout=layout)) as store:
                prep = store.flight.create("등록 재개")
                key = prep["id"]
                record = store.flight.records[key]
                record["inputs"]["arw"] = .0016
                record["stages"]["coeff"]["status"] = "completed"
                record["stages"]["register"]["status"] = "running"
                folder = layout.flight / key / "registration/jobs"
                for satellite, job in ids.items():
                    save(folder / job / "job.json", dict(id=job, name=satellite, status="done", stage="done",
                                                         progress=100, created_at="2019-01-01T00:00:00Z"))
                publish = jobs._publish_output

                def break_second(source, destination):
                    if destination.name == ids["GF2"]:
                        raise OSError("두 번째 이동 중단")
                    publish(source, destination)

                with patch.object(jobs, "_publish_output", side_effect=break_second):
                    with self.assertRaisesRegex(OSError, "두 번째"):
                        store.flight._publish(record, ids, lambda: None)
                self.assertTrue((layout.jobs / ids["GF1"] / "job.json").is_file())
                self.assertTrue((folder / ids["GF2"] / "job.json").is_file())
                self.assertEqual(store.list(), [])
                self.assertEqual(json.loads((layout.flight / key / "preparation.json").read_bytes())["publication"], ids)
            with closing(RunStore(layout.runtime, layout=layout)) as recovered:
                self.assertCountEqual([r["id"] for r in recovered.list()], ids.values())
                state = recovered.flight.get(key)
                self.assertNotIn("publication", state)
                self.assertEqual(state["stages"]["register"]["result"]["jobs"], ids)
                with patch.object(recovered._queue, "put", side_effect=AssertionError("중복 등록")):
                    retry = recovered.flight.action(key, "register", {"arw": .0016})
                self.assertEqual(retry["stages"]["register"]["status"], "completed")
                self.assertEqual(retry["stages"]["register"]["result"]["jobs"], ids)
                self.assertCountEqual([p.name for p in layout.jobs.iterdir()], ids.values())
