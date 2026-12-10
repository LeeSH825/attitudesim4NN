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


# 기존 표본 시각에서 동등한 것으로 확인한 버전에만 원래 평가 지문을 적용한다.
_SAMPLING_EQUIVALENT = {
    "acquisition.py": (
        "ac2c4598a73296407215b1ac682b7e2a204c960e879d05225b2aa354a680ac67",
        "f5fac8a7db5c8c5c499ae3c46c47ac514e1b38666c87e2db1ba18a0e5b716892",
    ),
    "data.py": (
        "676318538b0e5fc7ea3fd60c1bdb4bd3d1aa5553f8fb276bcd71f88c0764394e",
        "9bfbd0d55a1aeeed62e52930f94f84b788a494b3be3bf35a2bbd72c29c1b44ff",
    ),
    "experiment_metrics.py": (
        "8a1b22b3a2f39c9b1a779f535713a672b5028801ba3f01632f35fb7e813cbe58",
        "1472afa99256229b4191923f7a6de69feea06fc58ebe1981a93e8af0bd5d5bc8",
    ),
    "experiments.py": (
        "28aa1d04fdc17520b56fa9f578016a8a473b5245a345091f45e418ae5690d69e",
        "68c50ae9c9ea59aa00d3dd8744ea26a8d5b48fc3a700f0ada4a09e55433a04b1",
    ),
    "filter_analysis.py": (
        "2dacb25396c935cef5ab8d7fb99ab89cf104d8fc67638a4581223fe034d8ebfd",
        "58f36201ad375c7f49a26872f0c2ad021927de463492b3f3b9b21d36570ae020",
    ),
    "gain.py": (
        "0e3be5c5d01b3fd545381580d45f6d8e3e7dcc8e845d7cba2e28c68eab740852",
        "52e6be792539c2d1c683f77883498a3f8d0ae06e8c8ba6a7ccb5b0b059edc543",
    ),
    "measurements.py": (
        "f342d6fa726e4fa27ea8548e19554b3b999099f5268191b4f5964755b2aed94a",
        "1b94f311ae6a55bf010d6d6c68aeb6d6afa0aca871deb47603ff8a2e79d48a71",
    ),
    "processes.py": (
        "3bacc02b12c5412689ae23746228ac687f9902183cb6a5a82b669710e197b285",
        "d2d9856d54618bf1f596024c2e4208b8121932a1bb78bebabfa9e0fea75ad9c7",
    ),
    "profiles.py": (
        "7b09f8daf4e3cbd6cd5be7d7c7ea4249cf3cd353bcb226d32ba45ef4733dcb43",
        "82c75706af9adba0934e45c3d726c3569219f63b99a2ea2ea315590851bb2c2e",
    ),
    "rule_gate.py": (
        "6a407cb194e52eba70551a52acc46ecd88a20417e4b065fa6a2b32971cd1792b",
        "d4a1700500c4bff7feaff3ddac12bb296c5216bdd6c4e342e0f11540847c3a0c",
    ),
    "sensor_nn_mekf.py": (
        "d3c72b4f194336b05f434f27807dd53f13f65e076131085afb01852113c412a5",
        "593e249f36e06cc267fb996c1f68c1d9cc7a144143457c4baef7b339c9f6cbd3",
    ),
    "sensors.py": (
        "0dc1fb605efd564ef45db8783ad43014154b4954a04ecff65abb28bcca04e957",
        "f2654bfc93d2ee0676e4107ee0a1544ce01b7775f35b2e72a6838986514dce15",
    ),
    "simulation.py": (
        "8fec2791d8a16ff8d69d723f818d4519f8c92041d2470f6969d7f209bbb09e24",
        "6bf808cd6267f2865984a0fb0906155f7bc02d7b9730d3f8c17faf7e052aae56",
    ),
    "split_filter.py": (
        "89730abc5662110aaaf9f6b3f94b5b9dd7bb86a19d4128f1cc947e61038d75f2",
        "92fa75f29b02f8415350b2d07f1846ea062655380ec57978c591539861b13b27",
    ),
    "timing.py": (
        "c463acdc5c694e397a57daaa3fac40b87d8edeaee5f6c5dd6d939909b1117548",
        "a01500363ae9492932777f99377ea88d17626db6011a0d6165783919c33db913",
    ),
    "tracking.py": (
        "f38ae3f1768215566b24bfb86ce913fc3692b805417f75ef113e8b4c6d9b3a8f",
        "292f0647bce89d02440225a7e594dd6aeda74ee82009169b8782664d351ff698",
    ),
    "trusted_start.py": (
        "c807fca6beb561180dadb546d1d255700c7336b29f6ef8bc21a0779326672cc8",
        "96e891310ab7e6e97fe319c84ac10fa7d8b66382ef4ae38a8550a1e53102d6f8",
    ),
    "windows.py": (
        "93d6ed870e73c250dd29b4ff60e7730bd05456b4407ca50b9cddf5660dbec2fe",
        "aa544eca75c633d2e0987fb6c189754b7376eea19988d76ad71e2ca83fb025c0",
    ),
}


# 정확히 1초인 기존 격자에서 같은 값을 내는 파일 버전에만 적용한다.
_ONE_SECOND_EQUIVALENT = {
    "acquisition.py": (
        "9d6dbaf050c67d2097f4a0aa0eb55074013754f75ff4e2b79fb53edab4736cd8",
        "ac2c4598a73296407215b1ac682b7e2a204c960e879d05225b2aa354a680ac67",
    ),
    "mag_gate.py": (
        "2ee15cd9826645727651a650b9657d4334acaaed2a01d1174ad4d22933a96a94",
        "e73937f6c91e7f85cea12088cc1b2eb5e42584626e01c0c665fb475be0c802d6",
    ),
    "split_context.py": (
        "af6809a7df315eeb556714b9de511ca086243694e540e03a9d1ca29068f73d8b",
        "c34cbc29e95db2c6cc5613f4fd2f09665d9106e549a125b48a1da030f1b56d67",
    ),
    "split_filter.py": (
        "af0e50e8749e6235d0a936ae7732d9b823665fd208d77f97ae8b2122c98872eb",
        "89730abc5662110aaaf9f6b3f94b5b9dd7bb86a19d4128f1cc947e61038d75f2",
    ),
    "trusted_start.py": (
        "f816815bc189d194219a407be07d9aef3861ac0ff2898f6d3ab8d50b74eaf250",
        "c807fca6beb561180dadb546d1d255700c7336b29f6ef8bc21a0779326672cc8",
    ),
    "data.py": (
        "877920f11dfc5747e08c3f2b9ff4fa938bba1fa1ad06fe90075508bfc31c58c8",
        "676318538b0e5fc7ea3fd60c1bdb4bd3d1aa5553f8fb276bcd71f88c0764394e",
    ),
    "gain.py": (
        "edaa385e06257ab82e7b2d95e75fd1c786169140a8cfadf7cb32af132195cdfc",
        "0e3be5c5d01b3fd545381580d45f6d8e3e7dcc8e845d7cba2e28c68eab740852",
    ),
    "rule_gate.py": (
        "73e219a72899e535d580a79b42f74a380445e18e801f9dfad03a3cecc6be6782",
        "6a407cb194e52eba70551a52acc46ecd88a20417e4b065fa6a2b32971cd1792b",
    ),
    "sensors.py": (
        "24e99cb92b02651bce82b4d66eba6f0f6b8ad0f8cba3c5833f9c01ec2e5b7abf",
        "0dc1fb605efd564ef45db8783ad43014154b4954a04ecff65abb28bcca04e957",
    ),
    "experiments.py": (
        "6d4b7f2da420e8e10daf54b1ec707d61959769da40259dd7441fa68449c4e6d9",
        "28aa1d04fdc17520b56fa9f578016a8a473b5245a345091f45e418ae5690d69e",
    ),
}


def evaluation_digest(path, digest, *, previous_grid=False, non_gracefo=False):
    if non_gracefo or previous_grid:
        change = _ONE_SECOND_EQUIVALENT.get(path.name)
        if change and digest == change[0]:
            digest = change[1]
    sampling = _SAMPLING_EQUIVALENT.get(path.name)
    if sampling and digest == sampling[0]:
        digest = sampling[1]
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
