"""Compatibility import for environment.magnetic_field."""

if __package__:
    from .environment.magnetic_field import MAGNETIC_FIELD_MODELS, create_magnetic_field
else:
    from environment.magnetic_field import MAGNETIC_FIELD_MODELS, create_magnetic_field

__all__ = ["MAGNETIC_FIELD_MODELS", "create_magnetic_field"]
