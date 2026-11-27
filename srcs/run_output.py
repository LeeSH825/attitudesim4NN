"""Compatibility imports for recording.run_output."""

if __package__:
    from .recording.run_output import check_output_dir, save_environment_run
else:
    from recording.run_output import check_output_dir, save_environment_run

__all__ = ["check_output_dir", "save_environment_run"]
