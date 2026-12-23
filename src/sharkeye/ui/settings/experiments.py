"""Previous Experiments and Cloud Upload settings pages."""
import shutil
from pathlib import Path

import pandas as pd
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel, QSizePolicy, QMessageBox, QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox)
from PyQt6.QtCore import Qt, pyqtSignal, QUrl
from PyQt6.QtGui import (QDesktopServices)

from log_config import get_logger
from utility import get_results_dir
from sharkeye.storage.experiment import ExperimentStore, add_experiment_info, format_experiment_date
from sharkeye.ui.upload import start_background_upload

# Same logger name as before the move, so log lines read exactly as they did.
logger = get_logger("sharkeye.app")


def experiment_store():
    """An ExperimentStore over the current results folder (resolved on each call)."""
    return ExperimentStore(get_results_dir())


class HistoricalExperimentsPage(QWidget):
    """Minimal settings page: single button to remove all previous experiments."""
    results_cleared = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        if type(self) == HistoricalExperimentsPage:
            # Setup Layout
            layout = QVBoxLayout(self)

            self.checked = set()
            self.export_sharks_only = QCheckBox("Export only sharks to CSV")
            self.historical_experiments_settings = QTableWidget()
            self.historical_experiments_settings.setColumnCount(2)
            self.historical_experiments_settings.verticalHeader().setVisible(False)
            self.historical_experiments_settings.horizontalHeader().setVisible(False)
            self.historical_experiments_settings.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

            # Allow the table to expand vertically to fill available space
            self.historical_experiments_settings.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self.historical_experiments_settings.setMinimumHeight(200)

            self.populate_experiment_table()

            experiment_table = QVBoxLayout()
            experiment_table.addWidget(QLabel("Past Experiments"))
            experiment_table.addWidget(self.historical_experiments_settings)
            experiment_table.addWidget(self.export_sharks_only)

            experiment_buttons = QHBoxLayout()
            experiment_buttons.setContentsMargins(0, 0, 0, 0)
            experiment_buttons.setSpacing(8)

            export_selected = QPushButton("Export Selected Results")
            deleted_selected = QPushButton("Delete Selected Results")
            # upload_selected = QPushButton("Upload Selected Results to Cloud")
            select_all = QPushButton("Select All")

            # Make buttons expand horizontally and share space equally
            for btn in (export_selected, deleted_selected, select_all):
                btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            export_selected.clicked.connect(self.on_export)
            deleted_selected.clicked.connect(self.on_delete)
            # upload_selected.clicked.connect(self.on_upload)
            select_all.clicked.connect(self.on_select_all)

            experiment_buttons.addWidget(select_all)
            experiment_buttons.addWidget(export_selected)
            experiment_buttons.addWidget(deleted_selected)
            # experiment_buttons.addWidget(upload_selected)

            experiment_table.addLayout(experiment_buttons)

            # Results live in a per-user data folder that is hidden in Finder/Explorer
            # by default, so give users a direct way to get at the raw files.
            open_folder = QPushButton("Open Results Folder")
            open_folder.setToolTip(
                "Open the folder where experiments are saved. "
                "Select a single experiment first to open just that one."
            )
            open_folder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            open_folder.clicked.connect(self.on_open_results_folder)
            experiment_table.addWidget(open_folder)

            layout.addLayout(experiment_table)
            # Give the experiment_table (index 0) a stretch so the table area grows vertically
            layout.setStretch(0, 1)
            layout.addStretch(0)
    
    def find_checked_boxes(self):
        checked = set()
        for r in range(self.historical_experiments_settings.rowCount()):
            if self.historical_experiments_settings.cellWidget(r, 0).isChecked():
                checked.add(self.historical_experiments_settings.item(r, 1).data(Qt.ItemDataRole.UserRole))
        return checked
            
    def on_open_results_folder(self):
        """Open the results folder in Finder/Explorer.

        With exactly one experiment checked, open that experiment's folder;
        otherwise open the root folder that holds every experiment.
        """
        target = Path(get_results_dir())
        selected = self.find_checked_boxes()
        if len(selected) == 1:
            candidate = target / str(next(iter(selected)))
            if candidate.is_dir():
                target = candidate
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(target))):
            QMessageBox.warning(
                self, "Open Results Folder",
                f"Could not open the folder automatically. Results are saved in:\n\n{target}",
            )

    def on_export(self):
        selected = self.find_checked_boxes()
        if not selected:
            QMessageBox.information(self, "No Selection", "Please select at least one experiment to export.")
            return

        combined_dfs = []
        failures = []
        found_any = False

        for exp in selected:
            try:
                exp_path = Path(exp) if not isinstance(exp, Path) else exp
                store, exp_name = ExperimentStore.for_dir(exp_path)
                if not store.detection_dir(exp_name).is_dir():
                    continue

                for csv_file in store.list_detection_csvs(exp_name):
                    try:
                        df = store.read_csv(csv_file)
                        # Add provenance columns so user knows origin
                        df.insert(0, "experiment_folder", exp_path.name)
                        df.insert(1, "csv_source", csv_file.name)
                        combined_dfs.append(df)
                        found_any = True
                    except Exception as e:
                        failures.append(f"Failed to read {csv_file}: {e}")
            except Exception as e:
                failures.append(f"Error processing {exp}: {e}")

        if not found_any:
            QMessageBox.information(self, "No CSVs Found", "No CSV files were found in the selected experiments' detection_results folders.")
            return

        try:
            final_df = pd.concat(combined_dfs, ignore_index=True)
            if self.export_sharks_only.isChecked():
                    final_df = final_df.query('Label == "Shark"')
        except Exception as e:
            QMessageBox.critical(self, "Combine Error", f"Failed to combine CSVs: {e}")
            return

        save_path, _ = QFileDialog.getSaveFileName(self, "Save Combined CSV", "", "CSV Files (*.csv)")
        if not save_path:
            return

        try:
            final_df.to_csv(save_path, index=False)
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save combined CSV: {e}")
            return

        msg = f"Combined CSV saved to:\n{save_path}"
        if failures:
            msg += "\n\nSome files failed to be processed. See console for details."
        QMessageBox.information(self, "Export Complete", msg)
        
    
    def on_delete(self):
        selected = self.find_checked_boxes()
        if not selected:
            QMessageBox.information(self, "No Selection", "Please select at least one experiment to delete.")
            return
        try:
            reply = QMessageBox.question(
                self,
                "Confirm Deletion",
                f"This will permanently delete the results of {len(selected)} historical experiment{'s' * (len(selected) > 1)}. This action cannot be undone.\n\nDo you want to continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            removed = 0
            for exp in selected:
                shutil.rmtree(exp)
                removed += 1
            QMessageBox.information(self, "Experiments Deleted", f"{removed} experiment{'s' * (removed > 1)} deleted.")
            
            # Refresh Experiment Table
            self.populate_experiment_table()
        except Exception as e:
            QMessageBox.critical(self, "Deletion Error", f"Failed to delete some experiment: {e}")
            return
        
    def on_select_all(self):
        count_checked = len(self.find_checked_boxes())
        at_least_one_checked = (count_checked > 0 and count_checked < self.historical_experiments_settings.rowCount())
            
        for r in range(self.historical_experiments_settings.rowCount()):
            self.historical_experiments_settings.cellWidget(r, 0).setChecked(
                (not at_least_one_checked) * (abs(self.historical_experiments_settings.cellWidget(r, 0).isChecked() - 1))
            )
    
    def on_upload(self):
        checked = self.find_checked_boxes()
        logger.info(f"[upload] Manual upload requested for {len(checked)} selected experiment(s)")
        if not checked:
            QMessageBox.information(self, "No Selection", "Please select at least one experiment to upload.")
            return
        # Runs on a background thread with timeout + retry; the GUI stays responsive.
        start_background_upload(self, sorted(checked))


    def populate_experiment_table(self):
        store = experiment_store()
        # newest-first
        
        self.historical_experiments_settings.clearContents()
        self.historical_experiments_settings.setRowCount(0)

        for experiment in store.list_experiments():
            # First Column: Checkbox
            checkbox = QCheckBox()
            checkbox.setStyleSheet("margin-left:9%; margin-right:2.5%;")

            # Second Column: Experiments
            row_position = self.historical_experiments_settings.rowCount()
            exp_dir = store.experiment_dir(experiment)
            exp_date = format_experiment_date(experiment, to_human=True)
            exp_disp = exp_date + " " + add_experiment_info(exp_dir)

            item = QTableWidgetItem(exp_disp)
            item.setData(Qt.ItemDataRole.UserRole, exp_dir)
            self.historical_experiments_settings.insertRow(row_position)
            self.historical_experiments_settings.setItem(row_position, 1, item)
            self.historical_experiments_settings.setCellWidget(row_position, 0, checkbox)
                
        
        self.historical_experiments_settings.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.historical_experiments_settings.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.historical_experiments_settings.setShowGrid(False)

    def clear_all_results(self):
        root = Path(get_results_dir())
        if not root.exists():
            QMessageBox.information(self, "Nothing to Clear", "No historical results directory found.")
            return

        reply = QMessageBox.question(
            self,
            "Confirm Clear All",
            "This will permanently delete ALL historical experiment results. This action cannot be undone.\n\nDo you want to continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        removed = 0
        for child in root.iterdir():
            try:
                if child.is_dir():
                    # remove directory (only within results dir)
                    shutil.rmtree(child)
                    removed += 1
            except Exception:
                # ignore failures for individual items
                pass

        QMessageBox.information(self, "Cleared", f"Removed {removed} experiment folder(s).")
        self.results_cleared.emit()


class CloudUploadPage(HistoricalExperimentsPage):
    """ Page containing settings related to uploading experiments to Google Cloud Bucket"""
    def __init__(self, settings_obj, parent=None):
        super().__init__(parent)
        self.settings_obj = settings_obj
        # Convert setting string to a boolean
        enable_auto_upload_bool = self.settings_obj.enable_auto_upload

        # --- Layout setup ---
        layout = QVBoxLayout(self)

        self.checked = set()
        
        # --- Cloud Info Disclaimer ---
        cloud_info_disclaimer = QLabel("<i>Uploading via cloud will share selected experiments with the SharkEye development team</i>")
        layout.addWidget(cloud_info_disclaimer)

        # --- Auto-upload checkbox ---
        self.auto_upload_checkbox = QCheckBox("Enable automatic Cloud upload when saving")
        self.auto_upload_checkbox.setChecked(enable_auto_upload_bool)
        self.auto_upload_checkbox.clicked.connect(self._on_auto_upload_clicked)

        # --- Update check checkbox ---
        # Stored as "ignore_update"; the checkbox is the positive phrasing (checked = check).
        check_updates_bool = not self.settings_obj.ignore_update
        self.check_updates_checkbox = QCheckBox("Check for app updates on startup")
        self.check_updates_checkbox.setChecked(check_updates_bool)
        self.check_updates_checkbox.clicked.connect(self._on_check_updates_clicked)

        # --- Historical experiments table ---
        self.historical_experiments_settings = QTableWidget()
        self.historical_experiments_settings.setColumnCount(2)
        self.historical_experiments_settings.verticalHeader().setVisible(False)
        self.historical_experiments_settings.horizontalHeader().setVisible(False)
        self.historical_experiments_settings.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        # Allow the table to expand vertically
        self.historical_experiments_settings.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.historical_experiments_settings.setMinimumHeight(200)

        self.populate_experiment_table()

        # --- Experiment layout ---
        experiment_table = QVBoxLayout()
        experiment_table.addWidget(QLabel("Past Experiments"))
        experiment_table.addWidget(self.historical_experiments_settings)
        experiment_table.addWidget(self.auto_upload_checkbox)
        experiment_table.addWidget(self.check_updates_checkbox)

        # --- Buttons ---
        experiment_buttons = QHBoxLayout()
        experiment_buttons.setContentsMargins(0, 0, 0, 0)
        experiment_buttons.setSpacing(8)

        upload_selected = QPushButton("Upload Selected Results to Cloud")
        select_all = QPushButton("Select All")

        upload_selected.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        select_all.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        upload_selected.clicked.connect(self.on_upload)
        select_all.clicked.connect(self.on_select_all)

        experiment_buttons.addWidget(select_all)
        experiment_buttons.addWidget(upload_selected)

        experiment_table.addLayout(experiment_buttons)

        # --- Final layout assembly ---
        layout.addLayout(experiment_table, 1)
        experiment_table.setStretch(1, 1)

    def _on_auto_upload_clicked(self, checked):
        if not checked:
            logger.info("[upload] Auto-upload disabled by user")
            self.settings_obj.enable_auto_upload = False
            return
        reply = QMessageBox.question(
            self,
            "Enable Automatic Cloud Upload",
            "When enabled, experiments are automatically shared with the development team after you "
            "confirm detections or save label changes in review mode.\n\nEnable automatic cloud upload when saving?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            logger.info("[upload] Auto-upload enable declined at confirmation dialog")
            self.auto_upload_checkbox.blockSignals(True)
            self.auto_upload_checkbox.setChecked(False)
            self.auto_upload_checkbox.blockSignals(False)
            return
        logger.info("[upload] Auto-upload enabled by user")
        self.settings_obj.enable_auto_upload = True

    def _on_check_updates_clicked(self, checked):
        # Checkbox is positive ("check on startup"); the stored flag is the inverse.
        self.settings_obj.ignore_update = not checked
