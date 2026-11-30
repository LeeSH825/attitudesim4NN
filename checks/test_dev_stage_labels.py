"""제품 문구의 개발 단계 표기와 학습 코드의 두 컴퓨터 시험 고정값을 검사한다."""

import ast
import re
import unittest

from checks.stage0_runtime import PROJECT
from srcs.training.artifacts import code_sha256


PRODUCT_DIRS = ("stage2_web", "orbit_update", "scripts", "release-notes", "srcs", "env_check", "config")
EXTENSIONS = {".py", ".js", ".html", ".css", ".md", ".json", ".jsonc", ".ps1", ".sh",
              ".service", ".example", ".txt", ".yml", ".yaml", ".cmd", ".toml"}

LABELS = {
    "한국어": re.compile(r"(?<![0-9])[0-9]+(?:\s*[-~–]\s*[0-9]+)?\s?단계"),
    "영어": re.compile(r"\b[Ss][Tt][Aa][Gg][Ee](?:[ \-][0-9]+[a-c]?|[0-9]+[a-c])\b"),
    "하위 단계": re.compile(r"(?<![0-9A-Za-z_#.\-/])[23][abc](?![0-9A-Za-z_])"),
}

IDENTIFIERS = (
    # 다운로드 파일명과 스키마 이름 (stage2-0123456789ab.zip, stage9-split/1).
    r"\bstage[0-9]+-[\w./-]+",
    # 모듈·속성·저장 키 (stage9_jobs, stage3). 독립된 stage2a 같은 표기는 검사한다.
    r"\bstage(?![0-9]+[a-c]\b)[0-9]+[A-Za-z0-9_]*\b",
    # 클래스 이름 (Stage9Training). 독립된 Stage2a 같은 표기는 검사한다.
    r"\bStage(?![0-9]+[a-c]\b)[0-9]+\w*\b",
    # 상수·환경 변수 (STAGE2_SOURCE_DIR).
    r"\bSTAGE[0-9]+_\w+\b",
)
IDENTIFIER = re.compile("|".join(IDENTIFIERS), re.ASCII)
LINE_EXCEPTIONS = ()  # (저장소 상대 경로, 줄 일부, 이유)


def product_files():
    yield PROJECT / "README.md"
    runtime = PROJECT / "stage2_web" / "runtime"
    for folder in PRODUCT_DIRS:
        for directory, subdirs, files in (PROJECT / folder).walk():
            subdirs[:] = sorted(name for name in subdirs if name not in {"__pycache__", ".tmp", "runs"}
                                and directory / name != runtime)
            for name in sorted(files):
                path = directory / name
                if path.suffix.lower() in EXTENSIONS:
                    yield path


def stage_labels(line):
    # Mark identifier spans without changing the original word boundaries or whitespace.
    identifiers = [match.span() for match in IDENTIFIER.finditer(line)]
    labels = []
    for kind, pattern in LABELS.items():
        for match in pattern.finditer(line):
            if not any(start <= match.start() and match.end() <= end for start, end in identifiers):
                labels.append((kind, match.group()))
    return labels


class DevStageLabels(unittest.TestCase):
    def test_product_files(self):
        problems = []
        unused = set(LINE_EXCEPTIONS)
        for path in product_files():
            relative = path.relative_to(PROJECT).as_posix()
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for number, line in enumerate(lines, 1):
                matches = stage_labels(line)
                if not matches:
                    continue
                exceptions = [entry for entry in LINE_EXCEPTIONS if relative == entry[0] and entry[1] in line]
                if exceptions:
                    unused.difference_update(exceptions)
                    continue
                problems.extend(f"{relative}:{number} [{kind}] {label} | {line}" for kind, label in matches)
        problems.extend(f"쓰이지 않은 줄 예외: {entry}" for entry in sorted(unused))
        if problems:
            self.fail("\n" + "\n".join(problems))

    def test_development_labels(self):
        for line, kind, label in (
            ("3단계 창 길이", "한국어", "3단계"), ("4-5단계", "한국어", "4-5단계"),
            ("Stage 2 workspace", "영어", "Stage 2"), ("Stage-2", "영어", "Stage-2"),
            ("stage 2a", "영어", "stage 2a"), ("stage2a", "영어", "stage2a"), ("Stage2a", "영어", "Stage2a"),
            ("### 2b 자세 유도", "하위 단계", "2b"), ("<span>3a</span>", "하위 단계", "3a"),
            ("# 2c 참값", "하위 단계", "2c"), ("stage2_web의 Stage 2", "영어", "Stage 2"),
            ("stage2단계", "한국어", "2단계"), ("stage9-Stage 2", "영어", "Stage 2"),
            ("stage2_web-3단계", "한국어", "3단계"),
        ):
            with self.subTest(line=line):
                self.assertIn((kind, label), stage_labels(line))
        self.assertEqual(stage_labels("4-stage3 5단계"), [("한국어", "5단계")])

    def test_identifiers(self):
        for line in ("stage2_web", "stage9_jobs.py", '"stage3"', "stage9-split/1", "stage2-0123456789ab.zip",
                     "STAGE2_SOURCE_DIR", "pipeline-stage3", "Stage9Training", "#2a2a2a", "0x2a",
                     "3b4f9cba7bc00aed", "v1.2a", "stage9-run/stage2a"):
            with self.subTest(line=line):
                self.assertEqual(stage_labels(line), [])

    def test_training_code_pin(self):
        path = PROJECT / "checks/stage7_two_machine.py"
        statements = ast.parse(path.read_text(encoding="utf-8")).body
        pins = [ast.literal_eval(node.value) for node in statements if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "CODE_SHA256" for target in node.targets)]
        actual = code_sha256()
        self.assertEqual(pins, [actual],
                         f"학습 코드가 바뀌었으면 checks/stage7_two_machine.py의 CODE_SHA256을 새 값 {actual}으로 갱신하세요.")
