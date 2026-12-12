"""기존 센서 격자에서 바이트 동등성을 확인한 생성기의 데이터셋 지문."""

# 각 쌍은 현재 구현과 같은 10/1 Hz 결과를 내는 이전 구현의 실제 SHA-256이다.
# 다른 변경에는 적용하지 않는다. 이번 생성의 실제 소스 해시는 generation_source.json에 있다.
_EQUIVALENT = {
    # 보정 NN 모듈은 센서 폴더에 있지만 생성기가 읽지 않는다. v1.1.6에서 Brossard 방식을 넣으며 바뀌었다.
    "srcs/sensors/calibration.py": (
        "0f43e8d3bd941e277441b11b549148ea5dbd00a8a5d516c6c31726a3a84eb397",
        "6b822e7565762d3a9e57e2db9ba3056b2be8591fa3913e055dd00add50403e4d",
    ),
    "srcs/sensors/gyro_nn.py": (
        "eb7b3be3baef709979091d19769c415e5200907307c05233379f0c46b3b27ba6",
        "fa21bc0fc9c5379d26b63711dd1dae05fbaf14a5ab0e73c14dd77f5c4e622669",
    ),
    "srcs/sensors/measurements.py": (
        "f342d6fa726e4fa27ea8548e19554b3b999099f5268191b4f5964755b2aed94a",
        "1b94f311ae6a55bf010d6d6c68aeb6d6afa0aca871deb47603ff8a2e79d48a71",
    ),
    "srcs/sensors/processes.py": (
        "3bacc02b12c5412689ae23746228ac687f9902183cb6a5a82b669710e197b285",
        "d2d9856d54618bf1f596024c2e4208b8121932a1bb78bebabfa9e0fea75ad9c7",
    ),
    "srcs/sensors/profiles.py": (
        "7b09f8daf4e3cbd6cd5be7d7c7ea4249cf3cd353bcb226d32ba45ef4733dcb43",
        "82c75706af9adba0934e45c3d726c3569219f63b99a2ea2ea315590851bb2c2e",
    ),
    "srcs/sensors/simulation.py": (
        "8fec2791d8a16ff8d69d723f818d4519f8c92041d2470f6969d7f209bbb09e24",
        "6bf808cd6267f2865984a0fb0906155f7bc02d7b9730d3f8c17faf7e052aae56",
    ),
    "srcs/sensors/timing.py": (
        "c463acdc5c694e397a57daaa3fac40b87d8edeaee5f6c5dd6d939909b1117548",
        "a01500363ae9492932777f99377ea88d17626db6011a0d6165783919c33db913",
    ),
    "srcs/configs/truth.py": (
        "1eeeebc79d5d4c6e7ffca7c8191dc0201234f0d92e8bb1062df4beb5335b9515",
        "5cede5afdc5a7157103298954aec58cf8929152e199285f590c46b534f6c6d91",
    ),
    "srcs/configs/stage3.py": (
        "a0ca1b27f0e27f1b888d7d4dbe36633dfed59650c79efa51a0b24011dafe6aed",
        "4f62802d0787dba8b9b1be56c20aa8dfaac4bb706b88e682a555cc5984a42820",
    ),
    "srcs/datasets/writer.py": (
        "66f98928a8178553d13e3bfe6b3fd6f2fe40389ac650ffc83b5003bc2cf512d6",
        "afbf8c77f5d620e6537fec9c11d93655383a3be91afc0603294e99f438e2ce05",
    ),
    "srcs/disturbances/dataset.py": (
        "e42baacef273335d282abbf4718760d5da84f30f4e4f289536ec2a15437b6497",
        "036f287abf606e3dc690012addae1e873b020c00f356706cf1fef969a77e8b32",
    ),
}


def equivalent_grid_hash(name, digest):
    pair = _EQUIVALENT.get(name)
    return pair[1] if pair and pair[0] == digest else digest
