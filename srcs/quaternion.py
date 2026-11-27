"""Compatibility imports for the quaternion operations in attitude/quaternion.py."""

if __package__:
    from .attitude.quaternion import body, qangle, qconj, qexp, qlog, qmul, qnormalize, rotmat, skew
else:
    from attitude.quaternion import body, qangle, qconj, qexp, qlog, qmul, qnormalize, rotmat, skew

__all__ = ["body", "qangle", "qconj", "qexp", "qlog", "qmul", "qnormalize", "rotmat", "skew"]
