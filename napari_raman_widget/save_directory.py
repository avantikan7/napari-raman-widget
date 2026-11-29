"""Keep the acquisition directory when a plan has no save metadata."""

DEFAULT_SAVE_DIRECTORY = r"Z:\project-data"


class AcquisitionSaveDirectoryMixin:
    def setValue(self, value):
        previous = self.save_info.save_dir.text().strip()
        super().setValue(value)
        if not self.save_info.save_dir.text().strip():
            self.save_info.save_dir.setText(previous or DEFAULT_SAVE_DIRECTORY)
