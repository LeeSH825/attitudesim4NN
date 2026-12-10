"""Keep existing evaluations reusable across changes limited to their storage paths."""

# Experiment specifications include digests of entire source files. These exact
# revisions changed only path lookup and process setup. Any later byte change
# automatically gets its own digest and invalidates the old evaluation cache.
_PATH_ONLY_CHANGES = {}


# 기본 격자 요청에서만 이전 구현과 값이 같은 파일의 두 지문을 대응시킨다.
_GRID_EQUIVALENT_CHANGES = {
    "data.py": (
        "4d532bafd84b64d2015c3adf0df29d37c357678521072099e68a8351e4c4f356",
        "be9fb1239be78bdf2bdfbac0e4ef77133f81f6aac931875c82700924ab3e65d1",
    ),
    "experiment_metrics.py": (
        "dc9595fb8d50e1d3c00d267bb895e45747f459c9c85a293264253e1017111e6f",
        "2c36c363c31469e1c36a8d9d08340e76bd0f8121971093a05eadd0acf3e348d1",
    ),
    "experiments.py": (
        "cd96e6cc11401c52c1342799520fde393b441c04ad9b40e205357dc6535242ee",
        "24865548b1a8dd7a73358c2a1c9f20c990aa3ed14206ae53af7641a3e42322f5",
    ),
    "filter_analysis.py": (
        "58f36201ad375c7f49a26872f0c2ad021927de463492b3f3b9b21d36570ae020",
        "4b8bf3c5fca06759a13376daa0a317f3eea87977e62105515e9160df9d40dd6b",
    ),
    "gyro_nn.py": (
        "fa21bc0fc9c5379d26b63711dd1dae05fbaf14a5ab0e73c14dd77f5c4e622669",
        "d35b32c040c0abd8732afa6d092743469ec4c01caacd0a7972d75dd294c0958f",
    ),
    "options.py": (
        "b37cf03685920edaa7e52fb0ebfd8f2da49de05ebdb63481be8686db974b604d",
        None,
    ),
    "split_features.py": (
        "34c5ea5c46895f32cdbb9854f109e392a50e7355b8ef46a6a5fad7418b162de7",
        "b90888c3c4feb82e77dc5de378078d83b79df3dc1e55b1aa02e5272de7eaed01",
    ),
    "split_gain.py": (
        "4f85913626ce3d783ae83a977da71a6ace7d20634a7c5b03ddd1bb755eee58e6",
        "a2eadd89abcfa7cc3663df894bd197f98a5bd71e0d2fe3cfb9eedb8e4de78253",
    ),
}


# GRACE-FO가 없는 비교는 이전 버전의 같은 계산에 해당하는 지문을 사용한다.
_NON_GRACEFO_CHANGES = {
    # 같은 구간 합성과 센서 생성의 확장은 기존 BEE 저장 관측의 평가 계산에 관여하지 않는다.
    "gracefo_replay.py": (
        "ed91e0064228bfdf0d6fef9c4db76a47affed563d9d9b05b47902ad777f3470f",
        "9df968c392422b056a69a3889cc3c254b5c5375175e8af9ecb69bf1aa8d338c5",
    ),
    "simulation.py": (
        "6bf808cd6267f2865984a0fb0906155f7bc02d7b9730d3f8c17faf7e052aae56",
        "af20b768b208f2059dfc7b4a0c1b8cd5453fd94ff9ce67fb8225066559d2e64a",
    ),
    "stage9_checkpoints.py": (
        "3c6ff8aa56d26d44bd709384151f9698d31cbb9774fe3e1a6e68c2c39f45657a",
        "497c4cb0f8c9f1f8abc5c0b59bc97252822396581613e6c419c2889ac5706bf2",
    ),
    "data.py": (
        "9bfbd0d55a1aeeed62e52930f94f84b788a494b3be3bf35a2bbd72c29c1b44ff",
        "4d532bafd84b64d2015c3adf0df29d37c357678521072099e68a8351e4c4f356",
    ),
    "experiment_metrics.py": (
        "1472afa99256229b4191923f7a6de69feea06fc58ebe1981a93e8af0bd5d5bc8",
        "dc9595fb8d50e1d3c00d267bb895e45747f459c9c85a293264253e1017111e6f",
    ),
    "experiments.py": (
        "68c50ae9c9ea59aa00d3dd8744ea26a8d5b48fc3a700f0ada4a09e55433a04b1",
        "cd96e6cc11401c52c1342799520fde393b441c04ad9b40e205357dc6535242ee",
    ),
}


def evaluation_digest(path, digest, *, previous_grid=False, non_gracefo=False):
    if non_gracefo or previous_grid:
        change = _NON_GRACEFO_CHANGES.get(path.name)
        if change and digest == change[0]:
            digest = change[1]
    if previous_grid:
        equivalent = _GRID_EQUIVALENT_CHANGES.get(path.name)
        if equivalent and digest == equivalent[0]:
            return equivalent[1]
    change = _PATH_ONLY_CHANGES.get(path.name)
    if change and digest == change[0]:
        return change[1]
    return digest
