import sys
import os
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import hdf5plugin
import tifffile
from PIL import Image
import time
from collections import OrderedDict
import pyqtgraph as pg

import fs_budget
from scan_watcher_thread import ScanWatcherThread
from pg_image_tools import ImagePlotWidget
from image_stack_window import ImageStackWindow

TREE_CACHE_FILENAME = "ptychi_file_browser_tree_cache.csv"
RECON_LOG_FILENAME = "recon_completed.csv"

# ---- incremental "Add new scans" probing ----
# We probe S0001-style names one at a time rather than enumerating the base
# directory: a single-name lookup is one cheap RPC, while a readdir of a few
# thousand entries costs ~30 tokens. Cost therefore scales with how many scans
# are NEW, not with how big the directory has grown.
MAX_NEW_SCANS_PER_PASS = 20
CONSECUTIVE_MISSES_LIMIT = 3

# ---- log csv (beamline run log found next to the base path) ----
LOG_CSV_SCAN_COL = "scan"
LOG_CSV_SAMPLE_COL = "sample_name"
LOG_CSV_STEP_COL = "scan_step_size"
SCAN_BAD_LIST_FILENAME = "scan_bad_list.csv"
SCAN_BAD_SCAN_COL = "scan"
SCAN_BAD_FLAG_COL = "is bad"
# Four-state mark from the runtable's good/bad column. Older lists only carry
# 'is bad', which maps to 'bad' (yes) or 'unchecked' (no). New lists keep
# writing 'is bad' too -- yes when the row is red -- so older copies of this
# browser can still read them.
SCAN_STATUS_COL = "status"
SCAN_STATUSES = ("unchecked", "good", "reanalyze", "bad")   # click order
SCAN_STATUS_TEXT = {"unchecked": "\u2610", "good": "\u2714 good",
                    "reanalyze": "\u21bb reanalyze", "bad": "\u2718 bad"}
RUNTABLE_BAD_HEADER = "good/bad"
RUNTABLE_ZTRANS_COL = "BSZP_Ztrans"
LOG_CSV_VIEW_COLS = ["scan", "completed", "sample_name", "date", "time", "optics_name",
                     "ExpTime", "n_pos", "phi", "scan_type"]
# Log csv column -> header shown in the runtable, where the two differ
LOG_CSV_HEADER_NAMES = {"optics_name": "optic"}
# Widths the user drags in the runtable viewer, kept in QSettings as a
# {header text: width} json map so they survive a restart. sample_name is left
# out on purpose: its contents change completely from one run to the next, so it
# is refitted to the text on every rebuild.
RUNTABLE_WIDTHS_SETTING = "runtable_column_widths"
RUNTABLE_AUTOSIZE_COLS = (LOG_CSV_SAMPLE_COL,)

# ---- runtable plot pane ----
# Where the runtable's plots look for their data. Every subdir is relative to
# base_path.parent, the same place the log csv and the raw ptycho/ folders live.
# '{scan}' is the scan string from the table ("S0041"); '{scan3}' is its last
# three characters ("041"), the older three-digit run folder naming.
#
# Each source is tried in order and the first one that yields data wins, so a
# missing directory, a missing dataset or an unreadable file is never an error,
# just a reason to try the next entry. Files are matched by 'contains' or by
# 'ends_with', minus anything matching 'skip_ends_with', and 'pick' is 'newest'
# by modification time or 'first' alphabetically.
#
# '{datadir}' is the runtable's "data directory" box (ptycho, SAXS, WAXS or
# whatever is typed). 'only_datadir' limits a source to one choice of it: the
# preproc/ and results/ folders hold ptycho patterns, so they are skipped when
# looking at SAXS or WAXS data.
#
# 'file_per_dp' marks the raw detector folders, where a scan is written as one
# or more files of stacked patterns. The slice spinbox runs across all of
# them, in name order -- see _runtable_load_image.
RUNTABLE_IMAGE_DATASETS = ("/entry/data/data", "/entry/data/data00001")
RUNTABLE_MASTER_SUFFIX = "master.h5"
RUNTABLE_DATA_DIRS = ("ptycho", "SAXS", "WAXS")    # first is the default
RUNTABLE_IMAGE_SOURCES = (
    {"subdir": "preproc/{scan}", "contains": "_dp.", "pick": "newest", "datasets": ("/dp",),
     "only_datadir": "ptycho"},
    {"subdir": "results/{scan}", "contains": "_dp.", "pick": "newest", "datasets": ("/dp",),
     "only_datadir": "ptycho"},
    {"subdir": "{datadir}/{scan}",  "ends_with": ".h5", "skip_ends_with": RUNTABLE_MASTER_SUFFIX,
     "pick": "first", "file_per_dp": True, "datasets": RUNTABLE_IMAGE_DATASETS},
    {"subdir": "{datadir}/{scan3}", "ends_with": ".h5", "skip_ends_with": RUNTABLE_MASTER_SUFFIX,
     "pick": "first", "file_per_dp": True, "datasets": RUNTABLE_IMAGE_DATASETS},
)

# Positions come in two layouts: a '_para.' file's pair of 1d datasets in
# metres, or a detector master file's single (N, 2) dataset in mm holding the
# positions the scan was *told* to visit. The latter are marked 'nominal' and
# plotted in a different color, since they are not what was measured. 'scale'
# converts that file's units to microns.
RUNTABLE_NOMINAL_POSITIONS = "/entry/sample/positions"
RUNTABLE_SCATTER_SOURCES = (
    {"subdir": "preproc/{scan}", "contains": "_para.", "pick": "newest",
     "x": "/ppX", "y": "/ppY", "scale": 1e6, "only_datadir": "ptycho"},
    {"subdir": "results/{scan}", "contains": "_para.", "pick": "newest",
     "x": "/ppX", "y": "/ppY", "scale": 1e6, "only_datadir": "ptycho"},
    {"subdir": "{datadir}/{scan}",  "ends_with": RUNTABLE_MASTER_SUFFIX, "pick": "first",
     "xy": RUNTABLE_NOMINAL_POSITIONS, "scale": 1e3, "nominal": True},
    {"subdir": "{datadir}/{scan3}", "ends_with": RUNTABLE_MASTER_SUFFIX, "pick": "first",
     "xy": RUNTABLE_NOMINAL_POSITIONS, "scale": 1e3, "nominal": True},
)

RUNTABLE_NO_FILE_TEXT = "no file found"
RUNTABLE_FONT_POINT_SIZE = 10
RUNTABLE_SLICE_TOTAL_EMPTY = "/-"
RUNTABLE_TOTALS_TEXT = "Total diffraction patterns: %s, Total positions: %s"
HISTOGRAM_WIDTH = 100   # histogram/LUT panel of every image plot; pyqtgraph's default is ~160

# Main viewer: how many recently shown images are kept in memory
IMAGE_BUFFER_SIZE = 3
SAMPLE_NAME_DATASET = "/entry/sample/sample_name"

# Tree columns: the narrow widths 'Contract' returns to
TREE_COLUMN_WIDTHS = (50, 85, 50, 100)   # scan, param folder, recon, sample

# scan_step_size motor -> (displayed unit, multiplier from the unit in the csv).
# Everything not listed here is a real motor, stored in mm and shown in microns.
LOG_CSV_STEP_UNITS = {
    "time": ("ms", 1e3),   # csv is seconds
    "phi": ("deg", 1.0),   # csv is already degrees
}
LOG_CSV_STEP_DEFAULT_UNIT = ("um", 1e3)

from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QApplication, QLabel
from PyQt5.QtCore import Qt, QSettings, QEvent
from PyQt5.QtGui import QImage, QPixmap, QColor, QBrush

GOODNESS_COLORS = {
    'good': QColor(198, 239, 206),       # light green
    'reanalyze': QColor(255, 235, 156),  # light yellow
    'bad': QColor(255, 199, 206),        # light red
}

# Runtable row marked 'good' in its good/bad column
MARKED_GOOD_COLOR = QColor(189, 215, 238)  # light blue


# ----------------------------------------------------------------------
# Pure helpers - no filesystem access, no self. Kept at module level so they
# are trivially readable and testable on their own.
# ----------------------------------------------------------------------

def recon_sort_key(p):
    """
    Ordering key for recon filenames.

    Raises on a stem carrying neither '_idx' nor 'Niter'; callers that cannot
    guarantee the convention must catch that.
    """
    name = Path(p).stem

    if "_idx" in name:
        # recon_idx15_Niter20_60 -> 15
        return int(name.split("_idx")[1].split("_")[0])

    # recon_Niter200 -> 200
    return int(name.split("Niter")[-1].split("_")[0])


def pick_latest_recon(paths):
    """
    Choose the 'latest' recon file from a list of paths, BY NAME ONLY.

    Deliberately does no filesystem access. The previous implementation fell
    back to the newest mtime, which cost one stat() -- one NFS round trip --
    for every .h5 file in the folder, roughly 30 per param folder across a few
    thousand scans.

    Priority:
      1) largest N in the recon_Niter<N> convention (the normal case)
      2) largest recon_sort_key, which also understands the _idx form
      3) largest filename, so something sensible is always picked
    """
    if not paths:
        return None

    prefix, suffix = "recon_Niter", ".h5"
    best_niter, best_path = None, None
    for p in paths:
        name = p.name
        if not name.startswith(prefix) or not name.endswith(suffix):
            continue
        token = name[len(prefix):-len(suffix)].split("_", 1)[0]
        if token.isdigit():
            niter = int(token)
            if best_niter is None or niter > best_niter:
                best_niter, best_path = niter, p

    if best_path is not None:
        return best_path

    try:
        return max(paths, key=recon_sort_key)
    except (ValueError, IndexError):
        pass

    return max(paths, key=lambda p: p.name)


class RuntableWindow(QtWidgets.QDialog):
    """
    Non-blocking runtable viewer. A plain QDialog, except that it is a real
    window rather than a modal popup and it reports its own closing so the
    'bad' checkboxes can be written out.
    """

    def __init__(self, parent, on_close):
        super().__init__(parent)
        self.setWindowFlags(Qt.Window)
        self._on_close = on_close

    def closeEvent(self, event):
        self._on_close()
        super().closeEvent(event)


class PtychiReconBrowser(QtWidgets.QMainWindow):
    def __init__(self, ui_path, parent=None):
        super().__init__(parent)

        # Load UI
        uic.loadUi(ui_path, self)

        # ---- Basic UI setup ----
        # self.graphics_scene = QtWidgets.QGraphicsScene(self)
        # self.graphicsView_1.setScene(self.graphics_scene)

        self.base_path: Path | None = None
        self.viewChoice = ''
        self.res_m = 1.
        self.runtable_df = None
        self.scan_watcher = None
        self.scan_goodness = 'unknown'
        self.file_load_path = None

        # ---- log csv state ----
        self.log_csv_path = None       # Path to the chosen csv
        self.log_csv_df = None         # full DataFrame, only used by the viewer
        self.log_csv_ok = False        # the flag gating every log csv feature
        self._log_sample_by_scan = {}  # "S0042" -> sample name
        self._log_status_by_scan = {}  # "S0042" -> SCAN_STATUSES entry, mirrors scan_bad_list.csv
        self._log_csv_stat = None      # (st_mtime, st_size) guard
        self.runtable_window = None    # non-blocking viewer, kept alive on self
        self._image_stack_windows = []  # non-blocking builder windows, kept alive on self
        self._runtable_updating = False  # guard against itemChanged while rebuilding

        # ---- runtable plot pane (built lazily by the 'Show Plots' button) ----
        self._runtable_plot_panel = None   # the whole lower half, None until built
        self._runtable_plot_controls = None  # slice + log/transpose, in the button row
        self._runtable_image_plot = None   # ImagePlotWidget, left
        self._runtable_scatter = None      # pg.ScatterPlotItem, right
        self._runtable_plot_scan = None    # scan string currently plotted
        self._runtable_img_source = None   # file layout dict, see _runtable_load_image
        self._runtable_data_dir = RUNTABLE_DATA_DIRS[0]  # the "data directory" box
        self._runtable_dir_cache = {}      # folder -> DirEntry list, per refresh
        self._runtable_image_error = None  # unreadable-file message, or None
        self._runtable_scatter_error = None
        self._runtable_total_dp = None     # patterns in the scan, None if unknown
        self._runtable_total_pos = None    # scan positions, None if unknown

        # Main viewer: the last IMAGE_BUFFER_SIZE images read from disk, keyed
        # on (path, image choice, mtime, size) -> (data, pixel size, positions)
        self._image_buffer = OrderedDict()

        self.treeWidget_fileStructure.installEventFilter(self)
        # Right-click must not select (and so load) a row; see eventFilter
        self.treeWidget_fileStructure.viewport().installEventFilter(self)

        self._initialize_empty_data_containers()
        self._set_scan_watcher_ui('gray')
        self._setup_tree()
        self._connect_signals()
        self._setup_pyqtgraph_view()
        self.restore_window_size()
        self.load_base_path()
        self.on_base_path_entered()
        self._set_log_csv_ui()

        self.treeWidget_fileStructure.setContextMenuPolicy(Qt.CustomContextMenu)
        self.treeWidget_fileStructure.customContextMenuRequested.connect(self.on_tree_right_click)


    # ------------------------------------------------------------------
    # initialization
    # ------------------------------------------------------------------

    def _initialize_empty_data_containers(self):
        self._scan_row_items = {}     # scan_name -> QTreeWidgetItem
        self._seen_scans = set()      # just scan names
        self._seen_param_folders = {} # scan_name -> set(param_folder_paths)
        self._seen_recon_files = {}   # scan_name -> {param_folder_path -> set(recon_file_paths)}
        self._param_mtime_cache = {}  # scan_name -> (monotonic time, {param_path: mtime})


    def _setup_tree(self):
        """Initial tree configuration."""
        self.treeWidget_fileStructure.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.treeWidget_fileStructure.setUniformRowHeights(True)
        self.treeWidget_fileStructure.setRootIsDecorated(False)
        self.treeWidget_fileStructure.viewport().setMouseTracking(True)

        # Set initial column widths (pixels)
        for col, width in enumerate(TREE_COLUMN_WIDTHS):
            self.treeWidget_fileStructure.setColumnWidth(col, width)

        # Right-click a column number: Expand (fit the text) / Contract
        header = self.treeWidget_fileStructure.header()
        header.setContextMenuPolicy(Qt.CustomContextMenu)
        header.customContextMenuRequested.connect(self.on_tree_header_right_click)


    def on_tree_header_right_click(self, pos):
        tree = self.treeWidget_fileStructure
        col = tree.header().logicalIndexAt(pos)
        if col < 0:
            return

        menu = QtWidgets.QMenu(self)
        expand = menu.addAction("Expand")
        contract = menu.addAction("Contract")
        chosen = menu.exec_(tree.header().mapToGlobal(pos))

        if chosen is expand:
            # Wide enough for every row's text and the header, so nothing elides
            tree.resizeColumnToContents(col)
        elif chosen is contract and col < len(TREE_COLUMN_WIDTHS):
            tree.setColumnWidth(col, TREE_COLUMN_WIDTHS[col])


    def _connect_signals(self):
        """Wire UI signals (empty handlers for now)."""
        self.lineEdit_basePath.returnPressed.connect(self.on_base_path_entered)
        self.pushButton_browseBasePath.clicked.connect(self.on_browse_base_path)
        self.pushButton_populateTree.clicked.connect(self.on_populate_tree_clicked)
        self.pushButton_saveTree.clicked.connect(self.on_save_tree_clicked)
        self.pushButton_loadTree.clicked.connect(self.on_load_tree_clicked)
        self.treeWidget_fileStructure.itemClicked.connect(self.on_tree_item_clicked)
        self.treeWidget_fileStructure.currentItemChanged.connect(self.on_tree_selection_changed)
        self.pushButton_stopScanUpdate.clicked.connect(self.on_stop_scan_update)
        self.pushButton_updateScanGoodness.clicked.connect(self.on_update_scan_goodness)
        self.toolButton_tips.clicked.connect(self.show_secret_features)
        self.pushButton_addScan.clicked.connect(self.on_add_scan_clicked)
        self.pushButton_viewRuntable.clicked.connect(self.show_runtable_window)
        self.pushButton_createImageStack.clicked.connect(self.show_image_stack_window)


    def _setup_pyqtgraph_view(self):
        """
        Embed the reusable ImagePlotWidget into the placeholder widget and
        register the browser-specific right-click menu actions.

        Everything generic (measurement, cursor readout, lineout + resolution
        metric, filters, zoom) lives in pg_image_tools; only the actions that
        reach into this app's tree/file state are wired up here.
        """
        self.plot = ImagePlotWidget(
            self.graphicsView_1,
            info_label=self.label_plot_info,
            title_label=self.label_plot_1,
            transpose_checkbox=self.checkBox_transpose,
            log_checkbox=self.checkBox_logCmap,
        )
        self.plot.set_histogram_width(HISTOGRAM_WIDTH)
        # App-specific menu entries, above the widget's own block
        self.plot.add_menu_action(
            "Copy Param Folder Path", self._copy_current_param_path, at_top=True
        )
        self.plot.add_menu_action(
            "Copy Absolute File Path", self._copy_current_abs_file_path, at_top=True
        )
        self.plot.add_menu_separator(at_top=True)

        # "Full Probe Zoom" toggle — when checked, skip the square crop zoom
        self._full_probe_zoom_action = self.plot.add_menu_action(
            "Full Probe Zoom", checkable=True,
            after=self.plot.action_auto_colorscale,
        )


    def _copy_current_param_path(self):
        item = self.treeWidget_fileStructure.currentItem()
        if item is None:
            return
        param_path = Path(item.data(1, Qt.UserRole)).name
        QApplication.clipboard().setText(str(param_path))

    def _copy_current_abs_file_path(self):
        if self.file_load_path is None:
            return
        QApplication.clipboard().setText(str(self.file_load_path))


    # ------------------------------------------------------------------
    # util/misc
    # ------------------------------------------------------------------

    def set_item_tooltip(self, item, column):
        """
        Set tooltip for a single cell to match its visible text.
        """
        text = item.text(column)
        if text:
            item.setData(column, Qt.ToolTipRole, text)


    def add_to_tree(self, tree_row, tree_idx, folder_in):
        tree_row.setText(tree_idx, folder_in.name)
        tree_row.setData(tree_idx, Qt.UserRole, folder_in)
        tree_row.setData(tree_idx, Qt.ToolTipRole, folder_in.name)


    def save_base_path(self):
        settings = QSettings("temp", "PtychiFileBrowser")
        settings.setValue("last_base_path", str(self.base_path))


    def load_base_path(self):
        settings = QSettings("temp", "PtychiFileBrowser")
        last_path = settings.value("last_base_path", defaultValue="/mnt/micdata2/")
        if last_path:
            self.lineEdit_basePath.setText(last_path)
            
        
    def restore_window_size(self):
        settings = QSettings("temp", "PtychiFileBrowser")

        geom = settings.value("window_geometry")
        if geom is not None:
            self.restoreGeometry(geom)

        state = settings.value("window_state")
        if state is not None:
            self.restoreState(state)

        # Tree | plot divider; first run starts at the old 3:5 split
        splitter_state = settings.value("main_splitter_state")
        if splitter_state is None or not self.splitter_main.restoreState(splitter_state):
            self.splitter_main.setSizes([300, 500])


    def show_secret_features(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Hidden Features")

        layout = QtWidgets.QVBoxLayout(dlg)

        edit = QtWidgets.QTextEdit()
        edit.setReadOnly(True)
        edit.setPlainText(f"""
        Hidden Features / Shortcuts
                          
        Layout
        --- Drag the divider between tree and plot to resize them
        --- Right-click a tree column number → Expand (fit text) / Contract

        Populating
        --- Set Base Path and click Populate tree to start
        --- Populate tree is slow:
        ----- Try to save/load tree (as csv file), add each scan manually, or use scan auto updater

        Tree Navigation
        --- Up / Down    → switch scan number
        --- Left / Right → switch recon file
        --- , / .        → switch parameter folder
        --- k / l        → switch file type (for example: object_ph or probe_mag)
        --- Right click column 0 → refresh scan
        --- Right click column 1 → switch parameter folder
        --- Right click column 2 → switch recon file
        --- Right click loads nothing until a menu option is picked
        --- Last 3 images are kept in memory, so going back is instant
                          
        Plot
        --- Click on two points to get distance and lineout
        --- Open lineout viewer with right-click on plot
        ----- Lineout viewer right-click menu can be used to find the 25%-75% resolution or fit an error function
        --- By default, probe viewer is centered on mode 0, and the right-click menu can turn this off
        --- Right-click menu can copy parameter folder string (Ndp256...) or full path
        --- Right-click menu can change default zoom behavior ("View All" resets the zoom)
        --- "Copy to Clipboard" (above Export) copies the view as shown, as PNG

        Scan goodness
        --- Row color shows scan goodness, tracked as txt file in scan folder
        --- Green is a good ptycho recon, yellow marks a scan to reanalyze, red is bad data
        
        Sample names
        --- Log csv, then old 'runtable_full_.csv', then the raw data filename,
        ----- then /entry/sample/sample_name in master.h5, then in a data .h5, then a dash
        --- Log/runtable files must be located in parent of base path

        Log CSV / Runtable
        --- On Populate tree or Load tree, searches parent of base path for .csv files
        --- Duplicate scan numbers use the last row in the file
        --- "View Runtable" opens a filtered, color-coded table in its own window
        ----- Click "good/bad" to cycle: unchecked → good → reanalyze → bad (saved to scan_bad_list.csv)
        ----- Red: marked bad, or completed partial/no. Yellow: reanalyze
        ----- Blue: marked good. Green: has a ptycho recon. No color: neither
        ----- "optic" column is optics_name from the log csv
        ----- "data directory" (ptycho/SAXS/WAXS or typed) picks the raw folder the plots read
        ----- Slice runs across every data file in the scan folder
        ------- Blue positions are nominal, taken from a master.h5 when no "_para." file is found

        Create Image Stack
        --- Used to create tif or h5 image stack, optional cropping/phase correlation alignment

        Scan Auto Updater
        --- Every 10.0 s, checks a file "recon_completed.csv"
        --- Looks for new rows since last check, in the form S0001, i.e. four-digit run number
        --- Refreshes every scan number it finds
        --- Code to add to ptychi reconstruction script just after ptychi handles the reconstruction:
        import csv
        # append row to log file
        with open(os.path.join(data_main_dir, 'ptychi_recons', 'recon_completed.csv'), "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["S%04d" % scan_num])

        Deleting
        !!!These are irreversible, handle with caution!!!
        --- Right-click menu of each scan has several delete options, they all pop up a confirmation dialog
        ----- "Delete all reconstructions" deletes the entire scan folder
        ----- "Delete currently selected reconstruction" deletes entire parameter folder (e.g. starts with Ndp256)
        ----- "Delete intermediate reconstructions" deletes all files associated with intermediate iterations
        ------- Only targets current parameter folder, and will list every file before deletion
        --- Tips menu has "Delete reconstructions tool" button, which offers two range tools
        ----- "Delete intermediate" loops through every parameter folder within a scan range,
        ------- deleting all intermediate iteration files
        ----- "Delete empty" loops through every parameter folder within a scan range,
        ------- deleting any parameter folder that holds no recon (.h5) file
        ------- If a scan is left with no parameter folders, the whole scan folder is deleted too
        ----- Both list every path before anything is deleted
        """.strip())

        layout.addWidget(edit)

        btn_row = QtWidgets.QHBoxLayout()
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        fontSize_label = QtWidgets.QLabel("Font Size:")
        self.comboBox_fontSize = QtWidgets.QComboBox()
        self.comboBox_fontSize.addItems([str(s) for s in [6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24]])
        self.comboBox_fontSize.setCurrentText("10")
        self.comboBox_fontSize.currentTextChanged.connect(self.on_font_size_changed)
        del_tool_btn = QtWidgets.QPushButton("Delete reconstructions tool")
        del_tool_btn.setStyleSheet("background-color: red; color: white;")
        del_tool_btn.clicked.connect(lambda: (dlg.accept(), self.show_delete_recons_tool()))
        btn_row.addWidget(close_btn)
        btn_row.addWidget(fontSize_label)
        btn_row.addWidget(self.comboBox_fontSize)
        btn_row.addWidget(del_tool_btn)
        layout.addLayout(btn_row)

        dlg.resize(700, 400)
        dlg.exec()


    def on_font_size_changed(self, size_str):
        """
        Change the font size of every widget in the entire GUI (all open windows/dialogs).
        """
        try:
            size = int(size_str)
        except ValueError:
            return

        app = QApplication.instance()

        app_font = app.font()
        app_font.setPointSize(size)
        app.setFont(app_font)

        for widget in app.allWidgets():
            widget_font = widget.font()
            widget_font.setPointSize(size)
            widget.setFont(widget_font)


    def on_add_scan_clicked(self):
        """
        Show a dialog to add one scan or a range of scans.
        """
        max_scan_num = self._max_seen_scan_number()

        # Create dialog
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Add Scan")
        layout = QtWidgets.QVBoxLayout(dlg)

        # --- First scan combo ---
        layout.addWidget(QtWidgets.QLabel("Select or enter scan name:"))
        combo_first = QtWidgets.QComboBox()
        combo_first.setEditable(True)
        for idx in range(1, 11):
            combo_first.addItem(f"S{max_scan_num + idx:04d}")
        layout.addWidget(combo_first)

        # --- Range row: checkbox + second combo ---
        range_row = QtWidgets.QHBoxLayout()
        chk_range = QtWidgets.QCheckBox("Enter range")
        combo_last = QtWidgets.QComboBox()
        combo_last.setEditable(True)
        for idx in range(1, 11):
            combo_last.addItem(f"S{max_scan_num + idx:04d}")
        combo_last.setEnabled(False)
        range_row.addWidget(chk_range)
        range_row.addWidget(combo_last)
        layout.addLayout(range_row)

        chk_range.toggled.connect(combo_last.setEnabled)

        # --- OK / Cancel ---
        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(dlg.accept)
        button_box.rejected.connect(dlg.reject)
        layout.addWidget(button_box)

        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None

        def parse_scan(text):
            """Return scan number int if valid S#### format, else None."""
            t = text.strip()
            if len(t) == 5 and t.startswith("S") and t[1:].isdigit():
                return int(t[1:])
            return None

        first_num = parse_scan(combo_first.currentText())
        if first_num is None:
            QtWidgets.QMessageBox.warning(self, "Invalid Format",
                f"Invalid scan name: {combo_first.currentText()}\nExpected format: S#### (e.g., S0042)")
            return None

        if chk_range.isChecked():
            last_num = parse_scan(combo_last.currentText())
            if last_num is None:
                QtWidgets.QMessageBox.warning(self, "Invalid Format",
                    f"Invalid scan name: {combo_last.currentText()}\nExpected format: S#### (e.g., S0042)")
                return None
            scan_nums = range(min(first_num, last_num), max(first_num, last_num) + 1)
        else:
            scan_nums = [first_num]

        # Only pay for a re-read if at least one of these is a brand new row
        if any(f"S{num:04d}" not in self._scan_row_items for num in scan_nums):
            self.refresh_log_csv_for_new_scan()

        missing = []
        for num in scan_nums:
            scan_name = f"S{num:04d}"
            scan_path = self.base_path / scan_name
            if fs_budget.exists(scan_path):
                if scan_name in self._scan_row_items:
                    self._refresh_scan_row(scan_path)
                    print(f"Refreshed scan: {scan_name}")
                else:
                    self._add_scan_row(scan_path)
                    print(f"Added scan: {scan_name}")
            else:
                missing.append(str(scan_path))

        self.treeWidget_fileStructure.sortItems(0, Qt.AscendingOrder)

        # Keep the cached tree in step with what is now on screen.
        if len(missing) < len(list(scan_nums)):
            self.save_tree_to_csv()

        if missing:
            QtWidgets.QMessageBox.warning(self, "Scan Not Found",
                "The following scan folders were not found:\n" + "\n".join(missing))

        return None


    # ------------------------------------------------------------------
    # scan goodness
    # ------------------------------------------------------------------

    def on_update_scan_goodness(self):
        item = self.treeWidget_fileStructure.currentItem()
        if item is None:
            return

        scan_path = item.data(0, Qt.UserRole)
        if not isinstance(scan_path, Path):
            return

        self.write_scan_goodness(scan_path)
        item.setData(0, Qt.UserRole + 1, self.scan_goodness)
        self.apply_scan_goodness_style(item, item.data(0, Qt.UserRole+1))


    def write_scan_goodness(self, scan_path: Path):
        """
        Create / remove scan goodness files based on radio button state.
        """
        good_file = scan_path / "scan_is_good.txt"
        reanalyze_file = scan_path / "scan_should_be_reanalyzed.txt"
        bad_file = scan_path / "scan_is_bad.txt"

        def write(path, text):
            fs_budget.charge_write(path)
            path.write_text(text)

        def remove(path):
            # One op instead of exists() + unlink(): ask forgiveness rather
            # than permission, so a missing file costs a single round trip.
            fs_budget.charge_write(path)
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        if self.radioButton_good.isChecked():
            self.scan_goodness = 'good'
            write(good_file, "good\n")
            remove(reanalyze_file)
            remove(bad_file)

        elif self.radioButton_reanalyze.isChecked():
            self.scan_goodness = 'reanalyze'
            write(reanalyze_file, "reanalyze\n")
            remove(good_file)
            remove(bad_file)

        elif self.radioButton_bad.isChecked():
            self.scan_goodness = 'bad'
            write(bad_file, "bad\n")
            remove(good_file)
            remove(reanalyze_file)

        else:  # unknown
            self.scan_goodness = 'unknown'
            remove(good_file)
            remove(bad_file)
            # NOTE: pre-existing behaviour - reanalyze_file is deliberately
            # NOT removed here. Preserved as-is during the rate-limit change;
            # looks like a bug, but fixing it is a separate decision.


    def update_scan_goodness_ui(self, goodness: str):
        """
        Check the scan folder and update the radio buttons.
        """
        # Default: unknown
        self.radioButton_good.setChecked(True if goodness == 'good' else False)
        self.radioButton_reanalyze.setChecked(True if goodness == 'reanalyze' else False)
        self.radioButton_bad.setChecked(True if goodness == 'bad' else False)
        self.radioButton_unknown.setChecked(True if goodness == 'unknown' else False)


    def apply_scan_goodness_style(self, row_item: QtWidgets.QTreeWidgetItem, goodness: str):
        color = GOODNESS_COLORS.get(goodness, QBrush())
        for col in range(self.treeWidget_fileStructure.columnCount()):
            row_item.setBackground(col, color)


    # ------------------------------------------------------------------
    # thread logic
    # ------------------------------------------------------------------

    def start_scan_watcher(self):
        if self.base_path is None:
            return

        # Stop existing watcher
        if self.scan_watcher is not None:
            self.scan_watcher.stop()
            self.scan_watcher.wait()

        # self.scan_watcher = ScanWatcherThread(self.base_path, 
        #                                       seen_scans=self._seen_scans,
        #                                       seen_param_folders=self._seen_param_folders,
        #                                       seen_recon_files=self._seen_recon_files)
        # self.scan_watcher.scan_found.connect(self.on_scan_found)
        # self.scan_watcher.param_folder_found.connect(self.on_param_folder_found)
        # self.scan_watcher.recon_file_found.connect(self.on_recon_file_found)
        # self.scan_watcher.start()
        
        self.scan_watcher = ScanWatcherThread(Path(self.base_path), poll_interval=10.0)
        self.scan_watcher.scan_found.connect(self.on_scan_found)
        self.scan_watcher.finished_adding_scans.connect(self.on_finished_adding_scans)
        self.scan_watcher.start()


        self._set_scan_watcher_ui('running')

        
    def on_scan_found(self, scan_path: Path):
        print(f"New scan detected: {scan_path.name}")

        # The watcher no longer probes the folder before emitting - that cost
        # a round trip per log line - so a name in the log that has no folder
        # (yet) surfaces here as an OSError.
        try:
            if scan_path.name in self._scan_row_items:
                # Quiet: the batch sorts once in on_finished_adding_scans, and
                # a background update should not steal the user's selection.
                self._refresh_scan_row_quiet(scan_path)
            else:
                self.refresh_log_csv_for_new_scan()
                self._add_scan_row(scan_path)       # new → add row
        except OSError as exc:
            print(f"Skipping {scan_path.name}: {exc}")



    def on_finished_adding_scans(self):
        self.treeWidget_fileStructure.setSortingEnabled(True)
        self.treeWidget_fileStructure.sortByColumn(0, Qt.AscendingOrder)
        self.treeWidget_fileStructure.setSortingEnabled(False)

        # Keep the cache truthful: the watcher used to mutate the tree without
        # ever writing it back, so the cached tree silently went stale.
        # Once per batch, not once per scan.
        self.save_tree_to_csv()


    def on_param_folder_found(self, param_path: Path):
        # Update the row for this scan
        scan_name = param_path.parent.name
        self._add_param_row(self._scan_row_items.get(scan_name), scan_name, param_path)
        

    def on_recon_file_found(self, param_path: Path, recon_file: Path):
        scan_name = param_path.parent.name
        self._add_recon_row(self._scan_row_items.get(scan_name), scan_name, param_path, recon_file)


    def on_stop_scan_update(self):
        if self.scan_watcher is not None:
            self.scan_watcher.stop()
            self.scan_watcher.wait()
            self.scan_watcher = None
            self._set_scan_watcher_ui('stopped')
            print("Scan update stopped.")
        else:
            self.start_scan_watcher()


    def closeEvent(self, event):
        settings = QSettings("temp", "PtychiFileBrowser")

        self.save_scan_bad_list()

        settings.setValue("window_geometry", self.saveGeometry())
        settings.setValue("window_state", self.saveState())
        settings.setValue("main_splitter_state", self.splitter_main.saveState())

        if getattr(self, "scan_watcher", None) is not None:
            self.scan_watcher.stop()
            self.scan_watcher.wait()

        event.accept()


    def _set_scan_watcher_ui(self, status: str):
        if status == 'running':
            self.pushButton_stopScanUpdate.setEnabled(True)
            self.pushButton_stopScanUpdate.setText("Stop\nUpdating Scans")
            self.pushButton_stopScanUpdate.setStyleSheet("background-color: red; color: white;")
        elif status == 'gray':
            self.pushButton_stopScanUpdate.setEnabled(False)
            self.pushButton_stopScanUpdate.setText("Stopped\nUpdating Scans")
            self.pushButton_stopScanUpdate.setStyleSheet("background-color: lightgray; color: black;")
        elif status == 'stopped':
            self.pushButton_stopScanUpdate.setEnabled(True)
            self.pushButton_stopScanUpdate.setText("Start\nUpdating Scans")
            self.pushButton_stopScanUpdate.setStyleSheet("background-color: green; color: white;")


    # ------------------------------------------------------------------
    # file searching util
    # ------------------------------------------------------------------

    def find_recent_folder(self, dir_in):
        """
        Pick the 'current' param folder inside a scan folder, and list them all.

        Also sets self.scan_goodness from the marker files, which are detected
        by name out of the same directory read - they cost nothing extra.

        The folder returned here is the LAST BY NAME (no stat() needed).
        _populate_scan_row overrides it with _pick_current_param, which uses
        mtime and prefers folders that hold a recon .h5.
        """
        it = fs_budget.scandir(dir_in)
        names = {e.name for e in it}
        self.scan_goodness = (
            'good' if 'scan_is_good.txt' in names else
            'reanalyze' if 'scan_should_be_reanalyzed.txt' in names else
            'bad' if 'scan_is_bad.txt' in names else
            'unknown'
        )

        # NOT charged: is_dir() on a DirEntry is answered from the readdir
        # result we already paid for above, so it costs no extra round trip.
        subdirs = [e for e in it if e.is_dir(follow_symlinks=False)]

        if not subdirs:
            return None, None
        if len(subdirs) == 1:
            temp = Path(subdirs[0].path)
            return temp, [temp,]

        return Path(max(subdirs, key=lambda e: e.name).path), [Path(e.path) for e in subdirs]
    

    def get_latest_recon_file(self, dir_in, get_all_instead=False):
        """
        Find the latest recon file in dir_in.

        One directory read, no stat() calls - see pick_latest_recon for the
        selection rule.
        """
        h5_paths = [Path(e.path) for e in fs_budget.scandir(dir_in)
                    if e.name.endswith(".h5")]

        if get_all_instead:
            return h5_paths

        if not h5_paths:
            return None, None

        return pick_latest_recon(h5_paths), h5_paths



    # ------------------------------------------------------------------
    # read runtable
    # ------------------------------------------------------------------
    
    def load_runtable(self):
        """
        Load the runtable_full_*.csv corresponding to the current base_path.

        Returns
        -------
        pd.DataFrame or None
        """
        if self.base_path is None:
            return None

        parent = self.base_path.parent
        csv_name = f"runtable_full_{parent.name}.csv"
        csv_path = parent / csv_name

        if not fs_budget.exists(csv_path):
            return None

        try:
            fs_budget.charge_data_read(csv_path)
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"Failed to load runtable: {exc}")
            return None

        # Normalize run column to int if possible
        if "run" in df.columns:
            df["run"] = pd.to_numeric(df["run"], errors="coerce").astype("Int64")

        return df
    

    def get_sample_name_for_scan(self, scan_path: Path):
        """
        Return sample name for a scan folder S#### if available.
        Tries the log csv, then the runtable, then parsing a raw data filename,
        then /entry/sample/sample_name in the master file, and last the same
        path in the data h5 files. Any missing file or dataset is just a miss.
        """
        try:
            scan_num = int(scan_path.name[1:])
        except ValueError:
            return None

        # --- log csv lookup ---
        log_name = self.get_log_csv_sample_name(scan_path.name)
        if log_name:
            return log_name

        # --- runtable lookup ---
        if self.runtable_df is not None:
            if "run" in self.runtable_df.columns and "sample_name" in self.runtable_df.columns:
                match = self.runtable_df[self.runtable_df["run"] == scan_num]
                if not match.empty:
                    value = match.iloc[0]["sample_name"]
                    if pd.notna(value):
                        return str(value)

        # --- filesystem fallback ---
        base_dir = self.base_path.parent
        run_dir = base_dir / f"ptycho/{scan_num:03d}"
        if not fs_budget.is_dir(run_dir):
            run_dir = base_dir / f"ptycho/S{scan_num:04d}"
        if not fs_budget.is_dir(run_dir):
            return None

        try:
            names = sorted(e.name for e in fs_budget.scandir(run_dir))
        except OSError:
            return None

        # --- from a data filename: <sample>_<scan>_00001.h5 ---
        first = [n for n in names if n.endswith("00001.h5")]
        if first:
            sample_name = self._sample_name_from_filename(Path(first[0]).stem, scan_num)
            if sample_name:
                return sample_name

        # --- master file, then the data files ---
        masters = [n for n in names if n.endswith(RUNTABLE_MASTER_SUFFIX)]
        data_files = [n for n in names
                      if n.endswith(".h5") and not n.endswith(RUNTABLE_MASTER_SUFFIX)]
        for name in masters[:1] + data_files[:1]:
            sample_name = self._read_h5_sample_name(run_dir / name)
            if sample_name:
                return sample_name

        return None


    @staticmethod
    def _sample_name_from_filename(stem, scan_num):
        """
        'AP_EHEA1_30um_4731_00001' -> 'AP_EHEA1_30um'. The scan number is an
        exact token (4 digits, or 3 in older runs); failing that, the old rule
        of a token ending in the 3-digit number, glued to the sample name.
        """
        parts = stem.split("_")
        for token in (f"{scan_num:04d}", f"{scan_num:03d}", str(scan_num)):
            if token in parts[1:]:
                return "_".join(parts[:parts.index(token, 1)]) or None
        for i, p in enumerate(parts):
            if p.endswith(f"{scan_num:03d}"):
                sample_name = ("_".join(parts[:i]) + "_" + p[:-3]) if i > 0 else p[:-3]
                return sample_name.strip("_") or None
        return None


    @staticmethod
    def _read_h5_sample_name(path):
        """SAMPLE_NAME_DATASET from an h5 file, or None on any failure."""
        try:
            fs_budget.charge_data_read(path)
            with h5py.File(path, "r") as f:
                value = f[SAMPLE_NAME_DATASET][()]
        except Exception:
            return None
        if isinstance(value, np.ndarray):
            value = value.ravel()[0] if value.size else None
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="replace")
        value = None if value is None else str(value).strip()
        return value or None


    # ------------------------------------------------------------------
    # log csv
    # ------------------------------------------------------------------

    def _set_log_csv_ui(self):
        """Enable the runtable viewer only when a usable log csv is loaded."""
        self.pushButton_viewRuntable.setEnabled(bool(self.log_csv_ok))


    def _clear_log_csv_state(self):
        self.log_csv_path = None
        self.log_csv_df = None
        self.log_csv_ok = False
        self._log_sample_by_scan = {}
        self._log_status_by_scan = {}
        self._log_csv_stat = None


    def _log_csv_stat_tuple(self, path: Path):
        """(mtime, size) of the csv, or None if it cannot be stat'ed."""
        try:
            st = fs_budget.stat(path)
        except OSError:
            return None
        return (st.st_mtime, st.st_size)


    def discover_log_csv(self):
        """
        Find the log csv in the parent of base_path.

        Reuses the remembered choice when it still applies, otherwise asks
        the user if more than one candidate exists.

        Returns
        -------
        Path or None
        """
        if self.base_path is None:
            return None

        settings = QSettings("temp", "PtychiFileBrowser")
        remembered_base = settings.value("log_csv_base_path")
        remembered_csv = settings.value("log_csv_path")
        if remembered_base == str(self.base_path) and remembered_csv:
            remembered_csv = Path(remembered_csv)
            if fs_budget.exists(remembered_csv):
                return remembered_csv

        try:
            # Skip the bad list we write ourselves - it has a 'scan' column
            # too, so it would otherwise pass as a log csv
            candidates = sorted(
                p for p in fs_budget.glob(self.base_path.parent, "*.csv")
                if p.name not in (SCAN_BAD_LIST_FILENAME, TREE_CACHE_FILENAME)
            )
        except OSError as exc:
            print(f"Failed to search for log csv: {exc}")
            return None

        if not candidates:
            return None

        if len(candidates) == 1:
            chosen = candidates[0]
        else:
            chosen = self._ask_which_log_csv(candidates)
            if chosen is None:
                return None

        settings.setValue("log_csv_base_path", str(self.base_path))
        settings.setValue("log_csv_path", str(chosen))
        return chosen


    def _ask_which_log_csv(self, candidates):
        """Popup asking which of several csv files to use. None if cancelled."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Select Log CSV")
        layout = QtWidgets.QVBoxLayout(dlg)

        layout.addWidget(QtWidgets.QLabel(
            f"Multiple csv files found in:\n{self.base_path.parent}\n\nSelect the run log to use:"
        ))

        combo = QtWidgets.QComboBox()
        for path in candidates:
            combo.addItem(path.name)
        layout.addWidget(combo)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(dlg.accept)
        button_box.rejected.connect(dlg.reject)
        layout.addWidget(button_box)

        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None

        return candidates[combo.currentIndex()]


    def _rebuild_scan_lookup(self, df):
        """
        Build {scan_name -> sample name or None} from a log csv DataFrame.

        Rows are walked in file order so a duplicate scan number keeps the
        last (highest row number) entry.
        """
        lookup = {}
        scans = df[LOG_CSV_SCAN_COL]
        samples = df[LOG_CSV_SAMPLE_COL] if LOG_CSV_SAMPLE_COL in df.columns else None

        for i in range(len(df)):
            scan_key = str(scans.iloc[i]).strip()
            if not scan_key:
                continue

            sample = None
            if samples is not None:
                value = samples.iloc[i]
                if pd.notna(value):
                    sample = str(value).strip() or None

            lookup[scan_key] = sample

        return lookup


    def load_log_csv(self):
        """
        Locate and fully read the log csv, setting self.log_csv_ok.

        Any failure (no file, unreadable, no 'scan' column) leaves the flag
        False so every log csv feature is skipped. The file is only opened
        read-only and closed immediately, so it is never locked.

        Returns
        -------
        bool
        """
        self._clear_log_csv_state()

        if self.base_path is None:
            self._set_log_csv_ui()
            return False

        csv_path = self.discover_log_csv()
        if csv_path is None:
            self._set_log_csv_ui()
            return False

        try:
            fs_budget.charge_data_read(csv_path)
            df = pd.read_csv(csv_path)
        except Exception as exc:
            print(f"Failed to load log csv: {exc}")
            self._set_log_csv_ui()
            return False

        if LOG_CSV_SCAN_COL not in df.columns:
            print(f"Log csv {csv_path.name} has no '{LOG_CSV_SCAN_COL}' column, skipping")
            self._set_log_csv_ui()
            return False

        self.log_csv_path = csv_path
        self.log_csv_df = df
        self._log_sample_by_scan = self._rebuild_scan_lookup(df)
        self._log_csv_stat = self._log_csv_stat_tuple(csv_path)
        self.log_csv_ok = True

        self.load_scan_bad_list()

        self._set_log_csv_ui()
        print(f"Loaded log csv from {csv_path}")
        return True


    def get_log_csv_sample_name(self, scan_name: str):
        """Sample name for an S#### scan from the log csv, or None."""
        if not self.log_csv_ok:
            return None
        return self._log_sample_by_scan.get(scan_name)


    # ------------------------------------------------------------------
    # scan bad list
    # ------------------------------------------------------------------

    @property
    def scan_bad_list_path(self):
        """Path of scan_bad_list.csv, alongside the log csv."""
        if self.log_csv_path is None:
            return None
        return self.log_csv_path.parent / SCAN_BAD_LIST_FILENAME


    def load_scan_bad_list(self):
        """
        Read scan_bad_list.csv into self._log_status_by_scan. A missing or
        unreadable file just leaves the mapping empty; it gets created by
        the next save.

        A list written before the four-state column existed has only 'is bad',
        which maps to 'bad' or 'unchecked'.
        """
        self._log_status_by_scan = {}

        path = self.scan_bad_list_path
        if path is None or not fs_budget.exists(path):
            return

        try:
            fs_budget.charge_data_read(path)
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"Failed to load {SCAN_BAD_LIST_FILENAME}: {exc}")
            return

        if SCAN_BAD_SCAN_COL not in df.columns:
            print(f"{SCAN_BAD_LIST_FILENAME} has unexpected columns, ignoring")
            return

        statuses = df[SCAN_STATUS_COL] if SCAN_STATUS_COL in df.columns else None
        flags = df[SCAN_BAD_FLAG_COL] if SCAN_BAD_FLAG_COL in df.columns else None
        if statuses is None and flags is None:
            print(f"{SCAN_BAD_LIST_FILENAME} has unexpected columns, ignoring")
            return

        for i, scan in enumerate(df[SCAN_BAD_SCAN_COL]):
            scan_key = str(scan).strip()
            if not scan_key:
                continue
            status = None
            if statuses is not None and pd.notna(statuses.iloc[i]):
                status = str(statuses.iloc[i]).strip().lower()
            if status not in SCAN_STATUSES:
                # old-style list, or a blank/unknown status cell
                is_bad = flags is not None and str(flags.iloc[i]).strip().lower() == "yes"
                status = "bad" if is_bad else "unchecked"
            self._log_status_by_scan[scan_key] = status


    def _log_completed_by_scan(self):
        """{scan -> completed} from the full log csv frame, last duplicate wins."""
        completed = {}
        df = self.log_csv_df
        if df is None or "completed" not in df.columns:
            return completed

        for scan, value in zip(df[LOG_CSV_SCAN_COL], df["completed"]):
            scan_key = str(scan).strip()
            if scan_key:
                completed[scan_key] = None if pd.isna(value) else value
        return completed


    def save_scan_bad_list(self):
        """
        Write scan_bad_list.csv next to the log csv, creating it if it does
        not exist yet. Called after the tree is built, when the runtable is
        refreshed or closed, and when the main window closes.

        'status' is the mark the user set; 'is bad' is yes whenever the row is
        red (marked bad, or completed partial/no), as older versions wrote it.
        """
        if not self.log_csv_ok:
            return

        path = self.scan_bad_list_path
        if path is None:
            return

        completed = self._log_completed_by_scan()
        rows = []
        for scan_key in self._log_sample_by_scan:
            status = self._log_status_by_scan.get(scan_key, "unchecked")
            color = self._runtable_row_color(scan_key, completed.get(scan_key), status)
            rows.append({
                SCAN_BAD_SCAN_COL: scan_key,
                SCAN_BAD_FLAG_COL: "yes" if color == GOODNESS_COLORS['bad'] else "no",
                SCAN_STATUS_COL: status,
            })

        try:
            fs_budget.charge_write(path)
            pd.DataFrame(
                rows, columns=[SCAN_BAD_SCAN_COL, SCAN_BAD_FLAG_COL, SCAN_STATUS_COL]
            ).to_csv(path, index=False)
        except Exception as exc:
            print(f"Failed to save {SCAN_BAD_LIST_FILENAME}: {exc}")
            return

        print(f"Saved scan bad list to {path}")


    def refresh_log_csv_for_new_scan(self):
        """
        Cheap re-read used when a brand new scan row is added, so scans
        measured after the csv was last read still pick up their info.

        Stats the file first and does no I/O at all when it has not changed.
        Otherwise only the scan and sample_name columns are parsed; the full
        frame behind the runtable viewer is refreshed only if that window is
        currently open.
        """
        if not self.log_csv_ok or self.log_csv_path is None:
            return

        stat = self._log_csv_stat_tuple(self.log_csv_path)
        if stat is None or stat == self._log_csv_stat:
            return

        viewer_open = self.runtable_window is not None and self.runtable_window.isVisible()

        try:
            fs_budget.charge_data_read(self.log_csv_path)
            if viewer_open:
                df = pd.read_csv(self.log_csv_path)
            else:
                df = pd.read_csv(
                    self.log_csv_path,
                    usecols=lambda c: c in (LOG_CSV_SCAN_COL, LOG_CSV_SAMPLE_COL),
                )
        except Exception as exc:
            print(f"Failed to re-read log csv: {exc}")
            return

        if LOG_CSV_SCAN_COL not in df.columns:
            return

        self._log_sample_by_scan = self._rebuild_scan_lookup(df)
        self._log_csv_stat = stat

        if viewer_open:
            self.log_csv_df = df
            self._rebuild_runtable_table()


    def reload_log_csv_full(self):
        """Full re-read of the already-chosen log csv (viewer Refresh button)."""
        if not self.log_csv_ok or self.log_csv_path is None:
            return

        try:
            fs_budget.charge_data_read(self.log_csv_path)
            df = pd.read_csv(self.log_csv_path)
        except Exception as exc:
            print(f"Failed to reload log csv: {exc}")
            return

        if LOG_CSV_SCAN_COL not in df.columns:
            return

        self.log_csv_df = df
        self._log_sample_by_scan = self._rebuild_scan_lookup(df)
        self._log_csv_stat = self._log_csv_stat_tuple(self.log_csv_path)


    # ------------------------------------------------------------------
    # runtable viewer
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_scan_step_size(text):
        """
        Parse a scan_step_size entry into {name: value in display units}.

        The entry is a space separated list of (name, step size) pairs, e.g.
        "X 0.000500 Z 0.000500" -> {"X": 0.5, "Z": 0.5}. Motors are stored in
        mm and shown in microns; the exceptions in LOG_CSV_STEP_UNITS ('time'
        in seconds shown as ms, 'phi' already in degrees) get their own
        conversion. Malformed pairs are skipped rather than raising.
        """
        if text is None or (isinstance(text, float) and pd.isna(text)):
            return {}

        tokens = str(text).split()
        steps = {}
        for i in range(0, len(tokens) - 1, 2):
            name = tokens[i]
            _, scale = LOG_CSV_STEP_UNITS.get(name, LOG_CSV_STEP_DEFAULT_UNIT)
            try:
                steps[name] = float(tokens[i + 1]) * scale
            except ValueError:
                continue
        return steps


    @staticmethod
    def _step_column_header(name):
        """Column header for one scan_step_size entry, e.g. 'X (um)'."""
        unit, _ = LOG_CSV_STEP_UNITS.get(name, LOG_CSV_STEP_DEFAULT_UNIT)
        return f"{name} ({unit})"


    def _runtable_columns(self, df):
        """
        Return (headers, step_motors) for the viewer.

        headers is the subset of LOG_CSV_VIEW_COLS present in the file, in
        that order, followed by one column per name found in scan_step_size
        (first-seen order).
        """
        headers = [c for c in LOG_CSV_VIEW_COLS if c in df.columns]

        step_motors = []
        if LOG_CSV_STEP_COL in df.columns:
            for value in df[LOG_CSV_STEP_COL]:
                for motor in self._parse_scan_step_size(value):
                    if motor not in step_motors:
                        step_motors.append(motor)

        return headers + [self._step_column_header(m) for m in step_motors], step_motors


    def _runtable_row_color(self, scan_key, completed_value, status="unchecked"):
        """
        Row color for the runtable, highest precedence first:
          red    - marked bad, or completed is partial/no
          yellow - marked reanalyze
          blue   - marked good
          green  - has a ptycho recon file in the tree
          none   - otherwise
        """
        completed = "" if completed_value is None else str(completed_value).strip().lower()
        if status == "bad" or completed in ("partial", "no"):
            return GOODNESS_COLORS['bad']
        if status == "reanalyze":
            return GOODNESS_COLORS['reanalyze']
        if status == "good":
            return MARKED_GOOD_COLOR

        row_item = self._scan_row_items.get(scan_key)
        if row_item is not None and isinstance(row_item.data(2, Qt.UserRole), Path):
            return GOODNESS_COLORS['good']
        return None


    def _rebuild_runtable_table(self):
        """Refill the runtable viewer's table from self.log_csv_df."""
        table = self.tableWidget_runtable
        df = self.log_csv_df

        self.label_runtablePath.setText(str(self.log_csv_path or ""))
        self.label_runtablePath.setToolTip(str(self.log_csv_path or ""))

        self._runtable_updating = True
        try:
            table.setSortingEnabled(False)
            table.clear()

            if df is None:
                table.setRowCount(0)
                table.setColumnCount(0)
                return

            headers, step_motors = self._runtable_columns(df)
            plain_cols = len(headers) - len(step_motors)
            ztrans_col = len(headers)
            status_col = ztrans_col + 1

            labels = [LOG_CSV_HEADER_NAMES.get(h, h) for h in headers]
            table.setColumnCount(len(headers) + 2)
            table.setHorizontalHeaderLabels(labels + [RUNTABLE_ZTRANS_COL, RUNTABLE_BAD_HEADER])
            table.setRowCount(len(df))

            completed = df["completed"] if "completed" in df.columns else None
            scans = df[LOG_CSV_SCAN_COL]
            ztrans = df[RUNTABLE_ZTRANS_COL] if RUNTABLE_ZTRANS_COL in df.columns else None

            for row in range(len(df)):
                for col in range(plain_cols):
                    value = df[headers[col]].iloc[row]
                    table.setItem(row, col, self._make_runtable_item(value))

                if step_motors:
                    steps = self._parse_scan_step_size(df[LOG_CSV_STEP_COL].iloc[row])
                    for offset, motor in enumerate(step_motors):
                        table.setItem(row, plain_cols + offset,
                                      self._make_runtable_item(steps.get(motor)))

                table.setItem(row, ztrans_col, self._make_runtable_item(
                    None if ztrans is None else ztrans.iloc[row]))

                scan_key = str(scans.iloc[row]).strip()
                completed_value = None if completed is None else completed.iloc[row]
                if completed_value is not None and pd.isna(completed_value):
                    completed_value = None

                status = self._log_status_by_scan.get(scan_key, "unchecked")
                table.setItem(row, status_col,
                              self._make_runtable_status_item(scan_key, completed_value, status))
                self._color_runtable_row(
                    row, self._runtable_row_color(scan_key, completed_value, status))

            table.setSortingEnabled(True)
            table.resizeColumnsToContents()
            self._apply_runtable_column_widths()
        finally:
            self._runtable_updating = False


    @staticmethod
    def _load_runtable_column_widths():
        """Widths saved by earlier sessions, as {header text: width}."""
        settings = QSettings("temp", "PtychiFileBrowser")
        try:
            widths = json.loads(settings.value(RUNTABLE_WIDTHS_SETTING) or "{}")
        except (TypeError, ValueError):
            return {}
        if not isinstance(widths, dict):
            return {}
        return {name: int(w) for name, w in widths.items()
                if isinstance(w, (int, float)) and w > 0}


    def _apply_runtable_column_widths(self):
        """
        Restore remembered widths over the resize-to-contents defaults. Columns
        never dragged by hand, and the autosized ones, keep their fitted width.
        Only called while _runtable_updating, so it does not save itself back.
        """
        table = self.tableWidget_runtable
        widths = self._load_runtable_column_widths()
        if not widths:
            return

        for col in range(table.columnCount()):
            header = table.horizontalHeaderItem(col)
            if header is None or header.text() in RUNTABLE_AUTOSIZE_COLS:
                continue
            width = widths.get(header.text())
            if width:
                table.setColumnWidth(col, width)


    def _on_runtable_column_resized(self, index, _old_width, new_width):
        """Remember a width the user just dragged. Rebuilds are ignored."""
        if self._runtable_updating:
            return

        header = self.tableWidget_runtable.horizontalHeaderItem(index)
        if header is None or header.text() in RUNTABLE_AUTOSIZE_COLS:
            return

        widths = self._load_runtable_column_widths()
        widths[header.text()] = int(new_width)
        QSettings("temp", "PtychiFileBrowser").setValue(
            RUNTABLE_WIDTHS_SETTING, json.dumps(widths)
        )


    def _color_runtable_row(self, row, color):
        """Paint every cell of one runtable row, including the checkbox cell."""
        table = self.tableWidget_runtable
        brush = color if color is not None else QBrush()
        for col in range(table.columnCount()):
            item = table.item(row, col)
            if item is not None:
                item.setBackground(brush)


    @staticmethod
    def _make_runtable_status_item(scan_key, completed_value, status):
        """
        The good/bad cell. A click cycles it through SCAN_STATUSES (see
        _on_runtable_cell_clicked). The scan and its completed value ride along
        on the item so a click still works after the table is sorted.
        """
        item = QtWidgets.QTableWidgetItem(SCAN_STATUS_TEXT[status])
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        item.setToolTip("Click to cycle: unchecked, good, reanalyze, bad")
        item.setData(Qt.UserRole, scan_key)
        item.setData(Qt.UserRole + 1,
                     None if completed_value is None else str(completed_value))
        item.setData(Qt.UserRole + 2, status)
        return item


    def _on_runtable_cell_clicked(self, row, column):
        """Advance the clicked good/bad cell to its next state and recolor."""
        table = self.tableWidget_runtable
        if self._runtable_updating or column != table.columnCount() - 1:
            return
        item = table.item(row, column)
        if item is None or item.data(Qt.UserRole) is None:
            return

        scan_key = item.data(Qt.UserRole)
        status = item.data(Qt.UserRole + 2)
        index = SCAN_STATUSES.index(status) if status in SCAN_STATUSES else 0
        status = SCAN_STATUSES[(index + 1) % len(SCAN_STATUSES)]
        self._log_status_by_scan[scan_key] = status

        self._runtable_updating = True
        try:
            item.setText(SCAN_STATUS_TEXT[status])
            item.setData(Qt.UserRole + 2, status)
            # item.row(), not row: with the table sorted on this column the
            # new text may already have moved the row
            self._color_runtable_row(
                item.row(), self._runtable_row_color(scan_key, item.data(Qt.UserRole + 1), status))
        finally:
            self._runtable_updating = False


    @staticmethod
    def _make_runtable_item(value):
        """
        Table cell for one value. Numbers go in as numbers so that sorting
        by a numeric column is numeric rather than lexicographic.
        """
        item = QtWidgets.QTableWidgetItem()
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)

        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return item

        if isinstance(value, (int, float, np.integer, np.floating)):
            item.setData(Qt.EditRole, float(value))
        else:
            item.setData(Qt.EditRole, str(value))

        return item


    def show_image_stack_window(self):
        """
        Open a new, independent image-stack builder window, seeded with
        whatever image is currently displayed. Unlike the runtable viewer,
        each click opens a fresh window (kept alive in a list) since a new
        stack naturally starts from whatever is currently selected.
        """
        window = ImageStackWindow(
            self,
            self.comboBox_imageChoice.currentText(),
            self.base_path,
            self.file_load_path,
        )
        self._image_stack_windows.append(window)
        window.show()


    def show_runtable_window(self):
        """
        Open the runtable viewer: a non-blocking, color-coded view of the
        log csv. The window is created once and reused so it can refresh
        itself while open.
        """
        if not self.log_csv_ok:
            return

        if self.runtable_window is None:
            dlg = RuntableWindow(self, self.save_scan_bad_list)
            dlg.setWindowTitle("Runtable")

            # Qt's 8pt default is small for a dense table; everything in the
            # window inherits this unless it sets a font of its own
            font = dlg.font()
            font.setPointSize(RUNTABLE_FONT_POINT_SIZE)
            dlg.setFont(font)

            layout = QtWidgets.QVBoxLayout(dlg)

            self.label_runtablePath = QtWidgets.QLabel()
            self.label_runtablePath.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(self.label_runtablePath)

            self.tableWidget_runtable = QtWidgets.QTableWidget()
            self.tableWidget_runtable.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.tableWidget_runtable.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.tableWidget_runtable.verticalHeader().setVisible(False)
            self.tableWidget_runtable.cellClicked.connect(self._on_runtable_cell_clicked)
            self.tableWidget_runtable.itemSelectionChanged.connect(
                self._on_runtable_row_selected
            )
            self.tableWidget_runtable.horizontalHeader().sectionResized.connect(
                self._on_runtable_column_resized
            )

            # The plot pane is added as the splitter's second widget the first
            # time 'Show Plots' is checked; until then the table has it all.
            self._runtable_splitter = QtWidgets.QSplitter(Qt.Vertical)
            self._runtable_splitter.addWidget(self.tableWidget_runtable)
            layout.addWidget(self._runtable_splitter)

            btn_row = QtWidgets.QHBoxLayout()
            close_btn = QtWidgets.QPushButton("Close")
            close_btn.clicked.connect(dlg.close)
            refresh_btn = QtWidgets.QPushButton("Refresh")
            refresh_btn.clicked.connect(self.on_runtable_refresh)
            plots_btn = QtWidgets.QPushButton("Show Plots")
            plots_btn.setCheckable(True)
            plots_btn.setToolTip(
                "Show a diffraction pattern and the scan positions for the selected scan"
            )
            plots_btn.toggled.connect(self._on_runtable_show_plots_toggled)

            # Which raw data folder the plots read: pick one or type your own
            self.comboBox_runtableDataDir = QtWidgets.QComboBox()
            self.comboBox_runtableDataDir.setEditable(True)
            self.comboBox_runtableDataDir.addItems(RUNTABLE_DATA_DIRS)
            self.comboBox_runtableDataDir.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
            self.comboBox_runtableDataDir.setToolTip(
                "Folder next to the base path that the plots read raw data from"
            )
            self.comboBox_runtableDataDir.lineEdit().editingFinished.connect(
                self._on_runtable_data_dir_changed)
            self.comboBox_runtableDataDir.activated.connect(self._on_runtable_data_dir_changed)

            btn_row.addWidget(close_btn)
            btn_row.addWidget(refresh_btn)
            btn_row.addWidget(plots_btn)
            btn_row.addWidget(QtWidgets.QLabel("data directory"))
            btn_row.addWidget(self.comboBox_runtableDataDir)
            btn_row.addWidget(self._build_runtable_plot_controls())
            btn_row.addStretch()
            layout.addLayout(btn_row)

            dlg.resize(1000, 600)
            self.runtable_window = dlg

        self._rebuild_runtable_table()
        self.runtable_window.show()
        self.runtable_window.raise_()
        self.runtable_window.activateWindow()


    def _on_runtable_data_dir_changed(self, *_):
        """Re-read the plots from the newly chosen data directory."""
        text = self.comboBox_runtableDataDir.currentText().strip().strip("/\\")
        if not text:
            text = RUNTABLE_DATA_DIRS[0]
            self.comboBox_runtableDataDir.setEditText(text)
        if text == self._runtable_data_dir:
            return
        self._runtable_data_dir = text
        self._runtable_img_source = None
        if self._runtable_plot_panel is not None and not self._runtable_plot_panel.isHidden():
            self._runtable_plot_scan = None    # force a replot of the same row
            self._on_runtable_row_selected()


    def on_runtable_refresh(self):
        """Persist the current checkboxes, then re-read the log csv and rebuild."""
        self.save_scan_bad_list()
        self.reload_log_csv_full()
        self._rebuild_runtable_table()


    # ------------------------------------------------------------------
    # runtable plot pane
    # ------------------------------------------------------------------

    @staticmethod
    def _elide_label(label, text, width=500):
        """Write text into a label elided in the middle, full text as tooltip."""
        label.setText(label.fontMetrics().elidedText(text, Qt.ElideMiddle, width))
        label.setToolTip(text)


    def _build_runtable_plot_controls(self):
        """
        The plot pane's controls, which live down in the dialog's button row
        so the pane itself is all plot. Built with the dialog, since the image
        widget binds the two checkboxes when the pane is built later, but only
        shown while the pane is.
        """
        self._runtable_plot_controls = QtWidgets.QWidget()
        controls = QtWidgets.QHBoxLayout(self._runtable_plot_controls)
        controls.setContentsMargins(0, 0, 0, 0)

        controls.addWidget(QtWidgets.QLabel("slice"))
        self.spinBox_runtableSlice = QtWidgets.QSpinBox()
        self.spinBox_runtableSlice.setRange(0, 0)
        self.spinBox_runtableSlice.setKeyboardTracking(False)
        self.spinBox_runtableSlice.valueChanged.connect(self._on_runtable_slice_changed)
        controls.addWidget(self.spinBox_runtableSlice)

        # How many slices the loaded file offers, i.e. the spinbox's own range
        self.label_runtableSliceTotal = QtWidgets.QLabel(RUNTABLE_SLICE_TOTAL_EMPTY)
        controls.addWidget(self.label_runtableSliceTotal)

        # Both on by default: diffraction patterns are unreadable linear, and
        # the detector's axes come in the other way round from pyqtgraph's
        self.checkBox_runtableLog = QtWidgets.QCheckBox("log")
        self.checkBox_runtableLog.setChecked(True)
        self.checkBox_runtableTranspose = QtWidgets.QCheckBox("transpose")
        self.checkBox_runtableTranspose.setChecked(True)
        controls.addWidget(self.checkBox_runtableLog)
        controls.addWidget(self.checkBox_runtableTranspose)

        # What the scan holds in total, which is not always what is paged
        # through above -- see _runtable_load_image
        self.label_runtableTotals = QtWidgets.QLabel()
        controls.addWidget(self.label_runtableTotals)
        self._refresh_runtable_totals()

        self._runtable_plot_controls.setVisible(False)
        return self._runtable_plot_controls


    def _build_runtable_plot_panel(self):
        """
        Build the lower half of the runtable: a diffraction pattern on the
        left and the scan positions on the right. Called once, on the first
        time the 'Show Plots' button is checked.
        """
        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)

        # Only shown when a file that is there, holding a dataset that is
        # there, still would not read -- see _read_runtable_slice
        self.label_runtableError = QtWidgets.QLabel()
        self.label_runtableError.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.label_runtableError.setStyleSheet(
            "QLabel { background-color: %s; color: #9c0006; padding: 2px; }"
            % GOODNESS_COLORS['bad'].name()
        )
        self.label_runtableError.setVisible(False)
        panel_layout.addWidget(self.label_runtableError)

        plots = QtWidgets.QSplitter(Qt.Horizontal)

        # --- left: one slice of the 3d diffraction data ---
        left = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.label_runtableImagePath = QtWidgets.QLabel()
        self.label_runtableImagePath.setTextInteractionFlags(Qt.TextSelectableByMouse)
        left_layout.addWidget(self.label_runtableImagePath)
        self._runtable_image_plot = ImagePlotWidget(
            title_label=self.label_runtableImagePath,
            log_checkbox=self.checkBox_runtableLog,
            transpose_checkbox=self.checkBox_runtableTranspose,
        )
        self._runtable_image_plot.set_histogram_width(HISTOGRAM_WIDTH)
        left_layout.addWidget(self._runtable_image_plot)
        plots.addWidget(left)

        # --- right: the scan positions ---
        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.label_runtableScatterPath = QtWidgets.QLabel()
        self.label_runtableScatterPath.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right_layout.addWidget(self.label_runtableScatterPath)
        scatter_plot = pg.PlotWidget()
        scatter_plot.setAspectLocked(True)
        scatter_plot.setLabel("bottom", "ppX (um)")
        scatter_plot.setLabel("left", "ppY (um)")
        self._scatter_brush_measured = pg.mkBrush(255, 0, 0, 180)
        self._scatter_brush_nominal = pg.mkBrush(0, 90, 255, 180)
        self._runtable_scatter = pg.ScatterPlotItem(
            size=5, pen=pg.mkPen(None), brush=self._scatter_brush_measured
        )
        scatter_plot.addItem(self._runtable_scatter)
        right_layout.addWidget(scatter_plot)
        plots.addWidget(right)

        plots.setSizes([500, 500])
        panel_layout.addWidget(plots)

        self._runtable_plot_panel = panel
        self._runtable_splitter.addWidget(panel)


    def _on_runtable_show_plots_toggled(self, checked):
        """Show or hide the plot pane, building it the first time round."""
        if checked and self._runtable_plot_panel is None:
            self._build_runtable_plot_panel()
            self._runtable_splitter.setSizes([350, 350])

        if self._runtable_plot_panel is not None:
            self._runtable_plot_panel.setVisible(checked)
        self._runtable_plot_controls.setVisible(checked)

        if checked:
            # Plot whatever row is already selected
            self._runtable_plot_scan = None
            self._on_runtable_row_selected()


    def _selected_runtable_scan(self):
        """
        The scan string of the selected runtable row, or None.

        Read off the good/bad column, where _make_runtable_status_item stashed it
        so it survives sorting, falling back to the visible first column.
        """
        table = self.tableWidget_runtable
        row = table.currentRow()
        if row < 0:
            return None

        item = table.item(row, table.columnCount() - 1)
        scan = None if item is None else item.data(Qt.UserRole)
        if scan is None:
            item = table.item(row, 0)
            scan = None if item is None else item.text()

        scan = str(scan).strip() if scan is not None else ""
        return scan or None


    def _on_runtable_row_selected(self):
        """Replot when the selected scan changes, if the plot pane is showing."""
        if self._runtable_updating:
            return
        if self._runtable_plot_panel is None or self._runtable_plot_panel.isHidden():
            return

        scan_str = self._selected_runtable_scan()
        if scan_str == self._runtable_plot_scan:
            return

        self._runtable_plot_scan = scan_str
        self._runtable_img_source = None   # a new scan means a new file search

        if scan_str is None:
            self._clear_runtable_plots()
            return

        # Both panes resolve files out of the same six folders; share one
        # directory read between them for this refresh.
        self._clear_runtable_dir_cache()
        self._update_runtable_image(scan_str)
        self._update_runtable_scatter(scan_str)
        self._clear_runtable_dir_cache()


    def _on_runtable_slice_changed(self, _value):
        """Re-read just the image; the cached source keeps this off the network."""
        if self._runtable_updating or self._runtable_plot_scan is None:
            return
        self._clear_runtable_dir_cache()
        self._update_runtable_image(self._runtable_plot_scan)
        self._clear_runtable_dir_cache()


    def _set_runtable_slice_range(self, n_slices, value):
        """Point the slice spinbox at a stack of n_slices, without replotting."""
        spin = self.spinBox_runtableSlice
        spin.blockSignals(True)
        spin.setMaximum(max(0, n_slices - 1))
        spin.setValue(value)
        spin.blockSignals(False)


    def _refresh_runtable_error(self):
        """
        Show the red banner if either plot hit a file it could not read, and
        hide it otherwise. A scan with no files at all is not a failure, so it
        leaves the banner alone.
        """
        parts = []
        if self._runtable_image_error:
            parts.append(f"image: {self._runtable_image_error}")
        if self._runtable_scatter_error:
            parts.append(f"positions: {self._runtable_scatter_error}")

        label = self.label_runtableError
        if not parts:
            label.clear()
            label.setToolTip("")
            label.setVisible(False)
            return

        self._elide_label(label, "   |   ".join(parts), width=900)
        label.setVisible(True)


    def _refresh_runtable_totals(self):
        """Restate what the selected scan holds; a dash where nothing was found."""
        self.label_runtableTotals.setText(RUNTABLE_TOTALS_TEXT % (
            "-" if self._runtable_total_dp is None else self._runtable_total_dp,
            "-" if self._runtable_total_pos is None else self._runtable_total_pos,
        ))


    def _clear_runtable_plots(self):
        """Blank both plots, e.g. when nothing is selected."""
        self._runtable_image_plot.clear_image()
        self._runtable_image_plot.set_title(RUNTABLE_NO_FILE_TEXT)
        self._set_runtable_slice_range(0, 0)
        self.label_runtableSliceTotal.setText(RUNTABLE_SLICE_TOTAL_EMPTY)
        self._runtable_scatter.setData(x=[], y=[])
        self._elide_label(self.label_runtableScatterPath, RUNTABLE_NO_FILE_TEXT)
        self._runtable_image_error = None
        self._runtable_scatter_error = None
        self._runtable_total_dp = None
        self._runtable_total_pos = None
        self._refresh_runtable_error()
        self._refresh_runtable_totals()


    def _update_runtable_image(self, scan_str):
        """Draw the requested slice for one scan, or blank the plot."""
        plot = self._runtable_image_plot
        index = self.spinBox_runtableSlice.value()

        data, path, total_dp, source, error = self._runtable_load_image(scan_str, index)

        self._runtable_image_error = error
        self._runtable_total_dp = None if data is None else total_dp
        self._refresh_runtable_error()
        self._refresh_runtable_totals()

        if data is None:
            self._runtable_img_source = None
            plot.clear_image()
            plot.set_title(RUNTABLE_NO_FILE_TEXT)
            self._set_runtable_slice_range(0, 0)
            self.label_runtableSliceTotal.setText(RUNTABLE_SLICE_TOTAL_EMPTY)
            return

        self._runtable_img_source = source
        # The loader already clamped the read into range; keep the spinbox
        # agreeing with what is on screen
        self._set_runtable_slice_range(total_dp, min(index, max(0, total_dp - 1)))
        self.label_runtableSliceTotal.setText(f"/{total_dp}")
        plot.set_title(str(path))
        plot.set_image(data)


    def _update_runtable_scatter(self, scan_str):
        """Draw the scan positions for one scan, or blank the plot."""
        x, y, path, nominal, error = self._runtable_load_scatter(scan_str)

        self._runtable_scatter_error = error
        self._runtable_total_pos = None if x is None else int(x.size)
        self._refresh_runtable_error()
        self._refresh_runtable_totals()

        if x is None:
            self._runtable_scatter.setData(x=[], y=[])
            self._elide_label(self.label_runtableScatterPath, RUNTABLE_NO_FILE_TEXT)
            return

        # Blue rather than red, and said out loud in the label: these are the
        # positions the scan was asked for, not the ones it reported
        self._runtable_scatter.setData(
            x=x, y=y,
            brush=self._scatter_brush_nominal if nominal else self._scatter_brush_measured,
        )
        self._elide_label(self.label_runtableScatterPath,
                          f"nominal positions - {path}" if nominal else str(path))


    # ---- file resolution for the plot pane ----

    def _runtable_sources(self, sources):
        """The entries of sources that apply to the current data directory."""
        datadir = self._runtable_data_dir
        return [src for src in sources
                if src.get("only_datadir") in (None, datadir)]


    def _runtable_pick_files(self, scan_str, source):
        """
        Resolve one RUNTABLE_*_SOURCES entry to a list of files.

        'newest' gives at most one file; 'first' gives every match in name
        order. A missing base path, a missing directory or an empty directory
        are all just a miss -- [] -- so the caller can move on to the next
        source.
        """
        if self.base_path is None:
            return []

        subdir = source["subdir"].format(
            scan=scan_str, scan3=scan_str[2:],
            datadir=self._runtable_data_dir,
        )
        folder = self.base_path.parent / subdir
        contains = source.get("contains")
        ends_with = source.get("ends_with")
        skip = source.get("skip_ends_with")

        def wanted(entry):
            if skip is not None and entry.name.endswith(skip):
                return False
            if ends_with is not None and not entry.name.endswith(ends_with):
                return False
            if contains is not None and contains not in entry.name:
                return False
            # NOT charged: is_file() comes from the readdir we already paid for
            return entry.is_file()

        try:
            hits = [e for e in self._runtable_list_dir(folder) if wanted(e)]

            if not hits:
                return []
            if source["pick"] == "newest":
                # One charged stat per candidate. DirEntry.stat() would be free
                # on Windows but is a real round trip on Linux/NFS, so we pay
                # for it openly rather than relying on the platform.
                newest = max(hits, key=lambda e: fs_budget.stat(e.path).st_mtime)
                return [Path(newest.path)]
            return sorted(Path(e.path) for e in hits)
        except OSError:
            return []


    def _runtable_pick_file(self, scan_str, source):
        """First file of _runtable_pick_files, and how many there were."""
        files = self._runtable_pick_files(scan_str, source)
        return (files[0] if files else None), len(files)


    def _runtable_list_dir(self, folder):
        """
        One directory read per folder, per plot refresh.

        RUNTABLE_IMAGE_SOURCES and RUNTABLE_SCATTER_SOURCES name the SAME
        folders, so without this cache a single refresh enumerated each of
        them twice - once for the image pane and once for the scatter pane.
        """
        key = str(folder)
        if key not in self._runtable_dir_cache:
            try:
                self._runtable_dir_cache[key] = fs_budget.scandir(folder)
            except OSError:
                self._runtable_dir_cache[key] = []
        return self._runtable_dir_cache[key]


    def _clear_runtable_dir_cache(self):
        """Drop the per-refresh listing cache so the next refresh sees disk."""
        self._runtable_dir_cache = {}


    @staticmethod
    def _read_runtable_slice(path, dataset_names, index):
        """
        Read one 2d slice out of an h5 file.

        Tries each name in dataset_names in turn. A 2d dataset is returned
        whole and the index ignored; a 3d one is indexed along dimension 0,
        clamped into range.

        Returns (result, error). result is (data, n_slices, dataset name), or
        None when nothing could be read. error is a message only when the file
        opened and held one of the names but the bytes would not come out --
        nearly always compressed data whose filter plugin is not installed --
        and stays None for the ordinary misses the caller expects to walk past.
        """
        try:
            fs_budget.charge_data_read(path)
            f = h5py.File(path, "r")
        except OSError as exc:
            return None, f"cannot open {path.name}: {exc}"

        try:
            with f:
                for name in dataset_names:
                    if name not in f:
                        continue
                    try:
                        dset = f[name]
                        if dset.ndim == 2:
                            return (np.asarray(dset[()]), 1, name), None
                        if dset.ndim == 3 and dset.shape[0] > 0:
                            i = min(max(index, 0), dset.shape[0] - 1)
                            return (np.asarray(dset[i]), dset.shape[0], name), None
                    except (OSError, ValueError, IndexError, TypeError) as exc:
                        return None, (f"could not read {name} in {path.name} "
                                      f"- HDF5 plugin may be required ({exc})")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            return None, f"could not read {path.name}: {exc}"

        return None, None


    @staticmethod
    def _count_runtable_slices(path, dataset_names):
        """
        Patterns in one file without reading any of them: (count, dataset
        name), or (None, None) when the file or dataset is missing/unreadable.
        """
        try:
            fs_budget.charge_data_read(path)
            with h5py.File(path, "r") as f:
                for name in dataset_names:
                    if name not in f:
                        continue
                    dset = f[name]
                    if dset.ndim == 2:
                        return 1, name
                    if dset.ndim == 3 and dset.shape[0] > 0:
                        return int(dset.shape[0]), name
        except (OSError, KeyError, ValueError, TypeError):
            pass
        return None, None


    @staticmethod
    def _locate_runtable_slice(source, index):
        """
        Map a scan-wide slice index to (file, index within that file).

        Every file but the last is taken to hold source['per_file'] patterns,
        which is how the detector writes them; the last holds
        source['last_file'].
        """
        files, per, last = source["files"], source["per_file"], source["last_file"]
        index = min(max(index, 0), max(0, source["total"] - 1))
        fi = min(index // per, len(files) - 1)
        local = index - fi * per
        n_here = last if fi == len(files) - 1 else per
        return files[fi], min(local, n_here - 1)


    def _runtable_load_image(self, scan_str, index):
        """
        Find and read a diffraction pattern for one scan.

        Returns (data, path, total_dp, source, error). total_dp is how many
        patterns the scan holds. In a raw detector folder holding several
        files that count runs across all of them, in name order, and index
        picks the file as well as the slice within it. source is the dict to
        cache for the next slice change: scan, files, dataset name, per_file,
        last_file and total.

        When nothing could be read the first four are empty and error carries
        the first real read failure, if there was one -- a scan with simply no
        files anywhere is not an error, so error stays None for it.
        """
        errors = []

        def note(error):
            if error and error not in errors:
                errors.append(error)

        cached = self._runtable_img_source
        if cached is not None and cached["scan"] == scan_str:
            path, local = self._locate_runtable_slice(cached, index)
            result, error = self._read_runtable_slice(path, (cached["name"],), local)
            if result is not None:
                return result[0], path, cached["total"], cached, None
            note(error)

        for source in self._runtable_sources(RUNTABLE_IMAGE_SOURCES):
            files = self._runtable_pick_files(scan_str, source)
            if not files:
                continue

            if source.get("file_per_dp") and len(files) > 1:
                # Count from the first and last file only: two cheap metadata
                # reads, whatever the number of files
                per, name = self._count_runtable_slices(files[0], source["datasets"])
                if per is None:
                    result, error = self._read_runtable_slice(files[0], source["datasets"], 0)
                    note(error)
                    continue
                last, _ = self._count_runtable_slices(files[-1], (name,))
                if last is None:
                    last = per
                layout = {"scan": scan_str, "files": files, "name": name,
                          "per_file": per, "last_file": last,
                          "total": per * (len(files) - 1) + last}
                path, local = self._locate_runtable_slice(layout, index)
                result, error = self._read_runtable_slice(path, (name,), local)
                if result is None:
                    note(error)
                    continue
                return result[0], path, layout["total"], layout, None

            path = files[0]
            result, error = self._read_runtable_slice(path, source["datasets"], index)
            if result is None:
                note(error)
                continue

            data, n_slices, name = result
            layout = {"scan": scan_str, "files": [path], "name": name,
                      "per_file": n_slices, "last_file": n_slices, "total": n_slices}
            return data, path, n_slices, layout, None

        return None, None, 0, None, (errors[0] if errors else None)


    @staticmethod
    def _read_runtable_positions(path, source):
        """
        Read one file's scan positions, in microns about their own centre.

        Handles both layouts a source can name: a pair of 1d datasets ('x' and
        'y'), or a single (N, 2) one ('xy') whose columns are x and y. The
        stage offset is subtracted either way -- what matters is the shape of
        the scan, not where on the stage it happened to sit.

        Returns ((x, y), error) on the same terms as _read_runtable_slice: the
        error is set only when the datasets were there but would not read.
        """
        names = (source["xy"],) if "xy" in source else (source["x"], source["y"])

        try:
            fs_budget.charge_data_read(path)
            f = h5py.File(path, "r")
        except OSError as exc:
            return None, f"cannot open {path.name}: {exc}"

        try:
            with f:
                if any(name not in f for name in names):
                    return None, None
                try:
                    if "xy" in source:
                        arr = np.asarray(f[names[0]][()], dtype=float)
                        if arr.ndim != 2 or arr.shape[1] < 2:
                            return None, None
                        x, y = arr[:, 0], arr[:, 1]
                    else:
                        x = np.asarray(f[names[0]][()], dtype=float).ravel()
                        y = np.asarray(f[names[1]][()], dtype=float).ravel()
                except (OSError, ValueError, TypeError) as exc:
                    return None, (f"could not read {' and '.join(names)} in "
                                  f"{path.name} - HDF5 plugin may be required ({exc})")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            return None, f"could not read {path.name}: {exc}"

        n = min(x.size, y.size)
        if n == 0:
            return None, None

        x, y = x[:n], y[:n]
        scale = source["scale"]
        return ((x - x.mean()) * scale, (y - y.mean()) * scale), None


    def _runtable_load_scatter(self, scan_str):
        """
        Find and read the scan positions for one scan.

        Returns (x, y, path, nominal, error). nominal is True when the
        positions came from a detector master file, i.e. where the scan was
        told to go rather than where it recorded going. When nothing could be
        read the first three are None and error carries the first real read
        failure, as in _runtable_load_image.
        """
        errors = []

        def note(error):
            if error and error not in errors:
                errors.append(error)

        for source in self._runtable_sources(RUNTABLE_SCATTER_SOURCES):
            path, _n_hits = self._runtable_pick_file(scan_str, source)
            if path is None:
                continue

            result, error = self._read_runtable_positions(path, source)
            if result is None:
                note(error)
                continue

            x, y = result
            return x, y, path, bool(source.get("nominal")), None

        return None, None, None, False, (errors[0] if errors else None)


    # ------------------------------------------------------------------
    # data loading
    # ------------------------------------------------------------------


    @staticmethod
    def resolve_display_path(recon_file: Path, extension: str) -> Path:
        """
        Map a recon_NiterN.h5 file plus a comboBox_imageChoice extension choice
        to the actual sibling file that choice refers to.
        """
        if extension == 'recon_NiterXXX.h5':
            return recon_file

        elif extension in ('recon_NiterXXX_ph.h5', 'recon_NiterXXX_mag.h5', 'recon_NiterXXX_pos.h5'):
            return recon_file

        elif extension in ('dp_sum.tiff', 'init_probe_mag.tiff'):
            return recon_file.parent / extension

        elif extension == 'init_positions.png':
            return recon_file.parent / extension

        else:
            base = extension.rsplit("Niter", 1)[0]
            suffix = recon_file.stem.split("recon_", 1)[1]
            return recon_file.parent / f"{base}{suffix}{Path(extension).suffix}"


    @staticmethod
    def read_image_and_pixel_size(file_path: Path, extension: str):
        """
        Read pixel data and pixel size (meters) from an already-resolved
        display file, dispatching purely on file suffix (and, for h5, on the
        mag/ph extension choice). Does not touch any browser state.

        Parameters
        ----------
        file_path : Path
        extension : str
            The comboBox_imageChoice text used to resolve file_path -- only
            consulted to distinguish magnitude vs. phase for .h5 files.

        Returns
        -------
        (data, pixel_size_m, positions_px) : (2d numpy array, float, np.ndarray | None)
        """
        positions_px = None

        if file_path.suffix in ('.h5', '.hdf5'):
            fs_budget.charge_data_read(file_path)
            with h5py.File(file_path, 'r') as f:
                if extension == 'recon_NiterXXX_mag.h5':
                    if len(f['object'].shape) == 2:
                        obj = np.abs(f['object'][()]).T
                    else:
                        obj = np.abs(f['object'][0][()]).T
                else:
                    if len(f['object'].shape) == 2:
                        obj = np.angle(f['object'][()]).T
                    else:
                        obj = np.angle(f['object'][0][()]).T
                pixel_size_m = float(f['obj_pixel_size_m'][()])
                if extension == 'recon_NiterXXX_pos.h5' and 'positions_px' in f:
                    positions_px = f['positions_px'][()]

        elif file_path.suffix in ('.tiff',):
            pixel_size_m = None
            fs_budget.charge_data_read(file_path)
            with tifffile.TiffFile(file_path) as tif:
                obj = tif.asarray()
                if 'pixel_size' in tif.imagej_metadata.keys():
                    pixel_size_m = 1e-6 * tif.imagej_metadata['pixel_size']

                elif 'xspacing' in tif.imagej_metadata.keys():
                    pixel_size_m = 1e-6 * tif.imagej_metadata['xspacing']

                if len(obj.shape) == 3:
                    obj = np.mean(obj, 2).T

                if 'object_' in file_path.stem:
                    obj = obj.T

        elif file_path.suffix in ('.png',):
            pixel_size_m = None
            fs_budget.charge_data_read(file_path)
            obj = Image.open(file_path).convert("L")  # L = grayscale
            obj = np.array(obj, dtype=np.float32).T

        else:
            raise ValueError(f"Unsupported image file suffix: {file_path.suffix}")

        return obj, pixel_size_m, positions_px


    def load_data_from_file(self, file_path: Path):
        """
        loading data from a file.

        Parameters
        ----------
        file_path : Path

        Returns
        -------
        data : 2d numpy array
        """
        extension = self.comboBox_imageChoice.currentText()
        self._positions_px = None  # reset on every load

        self.file_load_path = self.resolve_display_path(file_path, extension)

        # stat() rather than exists(): same single round trip, and the mtime
        # and size let the buffer notice a file rewritten in place
        try:
            st = fs_budget.stat(self.file_load_path)
        except OSError:
            return None

        key = (str(self.file_load_path), extension, st.st_mtime, st.st_size)
        cached = self._image_buffer.get(key)
        if cached is not None:
            self._image_buffer.move_to_end(key)
            obj, pixel_size_m, positions_px = cached
        else:
            obj, pixel_size_m, positions_px = self.read_image_and_pixel_size(
                self.file_load_path, extension)
            self._image_buffer[key] = (obj, pixel_size_m, positions_px)
            while len(self._image_buffer) > IMAGE_BUFFER_SIZE:
                self._image_buffer.popitem(last=False)

        if pixel_size_m is not None:
            self.res_m = pixel_size_m
        self._positions_px = positions_px

        return obj


    # ------------------------------------------------------------------
    # plotting
    # ------------------------------------------------------------------

    def display_data(self, data: np.ndarray, scan: int, sample_name: str):
        """
        Hand a 2D numpy array to the plot widget.

        Everything below this point (transpose, filters, log scale, overlays,
        readouts) is the plot widget's business — see pg_image_tools.
        """
        if data.ndim != 2:
            raise ValueError("display_data expects a 2D numpy array")

        self.plot.set_title(f"{scan}, {sample_name}\n{self.file_load_path}")
        self.plot.set_image(data, pixel_size_m=self.res_m)


    # New handler
    def on_tree_selection_changed(self, current: QtWidgets.QTreeWidgetItem, previous: QtWidgets.QTreeWidgetItem):
        if current is not None:
            # Determine the column you want to act on; e.g., column 2 for recon file
            self.on_tree_item_clicked(current, 2)

    
    def on_tree_item_clicked(self, item, column):
        """
        Handle clicks anywhere on a scan row.
        """
    
        # Try recon file first; fall back to param folder (col 1) for non-recon choices
        file_path = item.data(2, Qt.UserRole)

        if not isinstance(file_path, Path):
            param_path = item.data(1, Qt.UserRole)
            if not isinstance(param_path, Path) or not fs_budget.exists(param_path):
                return
            # Synthetic path: parent = param_path; stem is irrelevant for tiff/png choices
            file_path = param_path / "_"

        data = self.load_data_from_file(file_path)
        if data is None:
            return

        self.display_data(data, item.text(0), item.text(3))
        self._apply_probe_zoom()
        self._update_positions_overlay()
        self.update_scan_goodness_ui(item.data(0, Qt.UserRole + 1))


    def _apply_probe_zoom(self):
        """For probe images (wide+short), zoom to the leftmost H×H square."""
        if self._full_probe_zoom_action.isChecked():
            return
        extension = self.comboBox_imageChoice.currentText()
        if extension != 'init_probe_mag.tiff' and not extension.startswith('probe_mag'):
            return
        # Leftmost square: x in [0, H], y in [0, H]
        self.plot.zoom_to_left_square()


    def _update_positions_overlay(self):
        """Show scan positions as a red scatter overlay (only for _pos choice)."""
        pos = getattr(self, '_positions_px', None)
        if pos is None or len(pos) == 0:
            self.plot.clear_scatter_overlay()
            return
        # positions_px is (N, 2) in (row, col) = (y, x) convention stored as
        # offsets from center; shift to image center in pyqtgraph (axis 0 = x, axis 1 = y)
        nx, ny = self.plot.displayed_shape or (0, 0)
        self.plot.set_scatter_overlay(x=pos[:, 1] + nx / 2, y=pos[:, 0] + ny / 2)


    def on_tree_right_click(self, pos):
        item = self.treeWidget_fileStructure.itemAt(pos)
        if item is None:
            return

        # Get the column under the mouse
        index = self.treeWidget_fileStructure.indexAt(pos)
        column = index.column()
        scan_name = item.text(0)

        if column not in (0, 1, 2):
            return

        menu = QtWidgets.QMenu()

        if column == 0:
            # trigger an update of the file scan
            action = menu.addAction("Refresh scan")
            action.triggered.connect(
                lambda checked, p=(self.base_path / scan_name): self._refresh_scan_row(p)
            )
            remove_action = menu.addAction("Remove scan from list")
            remove_action.triggered.connect(
                lambda checked, n=scan_name, i=item: self._remove_scan_row(n, i)
            )

            # "Delete Reconstructions" submenu with red text via QWidgetAction
            delete_menu = QtWidgets.QMenu(menu)
            delete_menu.setStyleSheet(
                "QMenu::item { color: darkred; }"
                "QMenu::item:selected { background-color: #8b0000; color: white; }"
            )
            scan_path = self.base_path / scan_name
            del_all_action = delete_menu.addAction(f"Delete all reconstructions for '{scan_name}'")
            del_all_action.triggered.connect(
                lambda checked, n=scan_name, p=scan_path, i=item: self._delete_scan_folder(n, p, i)
            )
            param_path = item.data(1, Qt.UserRole)
            if isinstance(param_path, Path):
                del_current_action = delete_menu.addAction(
                    f"Delete currently selected reconstruction: '{param_path.name}'"
                )
                del_current_action.triggered.connect(
                    lambda checked, n=scan_name, p=param_path, i=item: self._delete_param_folder(n, p, i)
                )
                del_inter_action = delete_menu.addAction(
                    f"Delete intermediate reconstructions: '{param_path.name}'"
                )
                del_inter_action.triggered.connect(
                    lambda checked, n=scan_name, p=param_path: self._delete_intermediate_recons(n, p)
                )

            red_label = QtWidgets.QLabel("Delete Reconstructions Dialogs")
            red_label.setStyleSheet("color: red; font-weight: bold; padding: 2px 40px 2px 20px;")
            red_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            delete_widget_action = QtWidgets.QWidgetAction(menu)
            delete_widget_action.setDefaultWidget(red_label)
            delete_widget_action.setMenu(delete_menu)
            menu.addSeparator()
            menu.addAction(delete_widget_action)

        elif column == 1:  # column 1 stores param folder
            # Add all param folders for this scan to the menu
            for param_path in self._param_folders_by_mtime(scan_name):
                action = menu.addAction(param_path.name)
                # Use a lambda to capture param_path
                action.triggered.connect(lambda checked, p=param_path, i=item: self._switch_param_folder(i, scan_name, p))

        elif column == 2:  # column 1 stores param folder
            param_name = item.text(1)

            # Add all param folders for this scan to the menu
            # for recon_file in sorted(self._seen_recon_files[scan_name][param_name]):
            for recon_file in sorted(self._seen_recon_files[scan_name][param_name], key=self._recon_sort_key):
                action = menu.addAction(recon_file.name)
                # Use a lambda to capture recon_file
                action.triggered.connect(lambda checked, r=recon_file, i=item: self._switch_recon_file(i, r))

        chosen = menu.exec_(self.treeWidget_fileStructure.viewport().mapToGlobal(pos))

        # Dismissed without picking anything: load nothing (images can be big)
        if chosen is None:
            return
        # The action may have removed or replaced the row (refresh, remove, delete)
        if item.treeWidget() is None:
            return
        if self.treeWidget_fileStructure.currentItem() is not item:
            self.treeWidget_fileStructure.setCurrentItem(item)   # loads via currentItemChanged
        else:
            self.on_tree_item_clicked(item, 1)


    def _recon_sort_key(self, p: Path):
        return recon_sort_key(p)


    def _switch_param_folder(self, row_item, scan_name, param_path):
        """
        Update column 1 to a new param folder and refresh the latest recon in column 2.
        """
        # Update column 1
        self.add_to_tree(row_item, 1, param_path)

        # Get latest recon in this param folder
        latest_recon, all_recon = self.get_latest_recon_file(param_path)

        if latest_recon is not None:
            # Store all recon files
            for recon_file in all_recon:
                if recon_file not in self._seen_recon_files[scan_name][param_path.name]:
                    self._seen_recon_files[scan_name][param_path.name].add(recon_file)

            # Update column 2
            self._add_recon_row(row_item, scan_name, param_path, latest_recon)

        else:
            row_item.setText(2, "—")
            row_item.setData(2, Qt.ToolTipRole, "No recon file found")


    def _switch_recon_file(self, row_item, recon_file):
        # Update the displayed data
        self.add_to_tree(row_item, 2, recon_file)


    def _switch_recon_with_arrows(self, item, key):
        scan_name = item.text(0)

        param_path = item.data(1, Qt.UserRole)
        current_recon = item.data(2, Qt.UserRole)

        if not isinstance(param_path, Path) or not isinstance(current_recon, Path):
            return

        recon_list = sorted(
            self._seen_recon_files[scan_name][param_path.name],
            key=self._recon_sort_key
        )

        if not recon_list:
            return

        try:
            idx = recon_list.index(current_recon)
        except ValueError:
            return

        if key == Qt.Key_Right:
            new_idx = min(idx + 1, len(recon_list) - 1)
        else:  # left
            new_idx = max(idx - 1, 0)

        if new_idx == idx:
            return

        new_recon = recon_list[new_idx]

        # reuse your existing switch logic
        self._switch_recon_file(item, new_recon)


    def _switch_param_folder_with_keys(self, item, key):
        scan_name = item.text(0)
        current_param = item.data(1, Qt.UserRole)
        
        if not isinstance(current_param, Path):
            return
        
        # Get sorted list of param folders for this scan
        param_list = self._param_folders_by_mtime(scan_name)
        
        if not param_list:
            return
        
        try:
            idx = param_list.index(current_param)
        except ValueError:
            return
        
        if key == Qt.Key_Period:  # . key goes forward
            new_idx = min(idx + 1, len(param_list) - 1)
        else:  # Qt.Key_Comma goes backward
            new_idx = max(idx - 1, 0)
        
        if new_idx == idx:
            return
        
        new_param = param_list[new_idx]
        
        # Reuse existing switch logic
        self._switch_param_folder(item, scan_name, new_param)


    def _switch_image_choice_with_keys(self, key):
        """K = move comboBox up one entry, L = move down one entry."""
        n = self.comboBox_imageChoice.count()
        if n == 0:
            return
        idx = self.comboBox_imageChoice.currentIndex()
        if key == Qt.Key_K:
            new_idx = max(idx - 1, 0)
        else:  # Key_L
            new_idx = min(idx + 1, n - 1)
        if new_idx != idx:
            self.comboBox_imageChoice.setCurrentIndex(new_idx)


    def eventFilter(self, obj, event):
        # A right press would select the row under the mouse, and selecting
        # loads its image. Swallow it; the context menu still opens, and
        # on_tree_right_click loads the row only once an option is picked.
        if (obj is self.treeWidget_fileStructure.viewport()
                and event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick)
                and event.button() == Qt.RightButton):
            return True

        if obj is self.treeWidget_fileStructure and event.type() == QEvent.KeyPress:

            if event.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Comma, Qt.Key_Period, Qt.Key_K, Qt.Key_L):

                item = self.treeWidget_fileStructure.currentItem()
                if item is None:
                    return False

                # Handle left/right arrow keys for recon files (column 2)
                if event.key() in (Qt.Key_Left, Qt.Key_Right):
                    self._switch_recon_with_arrows(item, event.key())
                    self.on_tree_item_clicked(item, 2)
                    return True  # handled → stop default behavior

                # Handle comma/period keys for param folders (column 1)
                elif event.key() in (Qt.Key_Comma, Qt.Key_Period):
                    self._switch_param_folder_with_keys(item, event.key())
                    self.on_tree_item_clicked(item, 1)
                    return True  # handled → stop default behavior

                # Handle k/l keys for comboBox image choice
                elif event.key() in (Qt.Key_K, Qt.Key_L):
                    self._switch_image_choice_with_keys(event.key())
                    self.on_tree_item_clicked(item, 2)
                    return True  # handled → stop default behavior

        return super().eventFilter(obj, event)


    # ------------------------------------------------------------------
    # scan tree
    # ------------------------------------------------------------------

    def iter_scan_folders(self):
        if self.base_path is None or not fs_budget.exists(self.base_path):
            return

        for entry in fs_budget.scandir(self.base_path):
            name = entry.name
            if len(name) == 5 and name.startswith("S") and name[1:].isdigit():
                yield Path(entry.path)


    def on_populate_tree_clicked(self):
        """
        Handler for pushButton_populateTree.

        Offers four ways to fill the tree, cheapest first. The full walk is
        last and guarded by its own warning, because on an NFS mount it is the
        only one that costs minutes rather than seconds.
        """
        has_cache = (self.base_path is not None
                     and fs_budget.exists(self.base_path / TREE_CACHE_FILENAME))

        # The incremental options need existing in-memory rows to build on.
        has_rows = bool(self._seen_scans)

        if not has_cache and not has_rows:
            # Nothing to be incremental about - only the full walk makes sense.
            if self._confirm_full_walk():
                self.populate_tree_with_scans()
            return

        dlg = QtWidgets.QMessageBox(self)
        dlg.setWindowTitle("Populate Tree")
        dlg.setText("How do you want to fill the tree?")
        dlg.setInformativeText(
            "Loading the cache and the two incremental options are fast.\n"
            "Reading the full file structure re-reads every scan folder on "
            "the file server and is slow."
        )

        load_btn = new_btn = log_btn = None
        if has_cache:
            load_btn = dlg.addButton("Load cached files",
                                     QtWidgets.QMessageBox.AcceptRole)
        if has_rows:
            new_btn = dlg.addButton("Add new scans",
                                    QtWidgets.QMessageBox.ActionRole)
            log_btn = dlg.addButton("Refresh from reconstruction log",
                                    QtWidgets.QMessageBox.ActionRole)
        read_btn = dlg.addButton("Read full file structure",
                                 QtWidgets.QMessageBox.DestructiveRole)
        dlg.addButton(QtWidgets.QMessageBox.Cancel)

        dlg.setDefaultButton(load_btn if load_btn is not None else read_btn)
        dlg.exec_()
        clicked = dlg.clickedButton()

        if clicked is load_btn and load_btn is not None:
            self.load_tree_from_csv()
        elif clicked is new_btn and new_btn is not None:
            self.add_new_scans()
        elif clicked is log_btn and log_btn is not None:
            self.refresh_from_recon_log()
        elif clicked is read_btn:
            if self._confirm_full_walk():
                self.populate_tree_with_scans()
        else:
            return  # Cancel, or dismissed without a choice


    def _confirm_full_walk(self):
        """
        Second confirmation before the expensive full walk.

        Returns True if the user wants to go ahead.
        """
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Scan the full tree?",
            "Scanning the full tree can be very slow.\n\n"
            f"Estimated time: about {fs_budget.ESTIMATED_FULL_WALK_MINUTES} minutes "
            f"at the current limit of {fs_budget.RATE_OPS_PER_SEC:.0f} "
            "filesystem operations per second.\n\n"
            "This reads every scan folder on the file server. Proceed?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return answer == QtWidgets.QMessageBox.Yes


    def _max_seen_scan_number(self):
        """Largest S#### number currently in the tree, or 0 if there are none."""
        max_scan_num = 0
        for scan_name in self._seen_scans:
            if len(scan_name) == 5 and scan_name.startswith("S") and scan_name[1:].isdigit():
                max_scan_num = max(max_scan_num, int(scan_name[1:]))
        return max_scan_num


    def add_new_scans(self):
        """
        Add scan folders numbered above the highest one already in the tree.

        Probes consecutive names one at a time rather than enumerating the
        base directory: a single-name lookup is one cheap round trip, whereas
        a readdir of a few thousand entries costs ~30. Cost therefore scales
        with how many scans are new, not with how large the directory is.

        Stops after CONSECUTIVE_MISSES_LIMIT misses in a row, or once
        MAX_NEW_SCANS_PER_PASS scans have been added.
        """
        if self.base_path is None:
            return

        start_num = self._max_seen_scan_number()
        added, misses, num = [], 0, start_num
        hit_cap = False

        fs_budget.BUDGET.reset_cancel()
        self.treeWidget_fileStructure.setUpdatesEnabled(False)
        try:
            while misses < CONSECUTIVE_MISSES_LIMIT:
                if len(added) >= MAX_NEW_SCANS_PER_PASS:
                    hit_cap = True
                    break

                num += 1
                scan_name = f"S{num:04d}"
                scan_path = self.base_path / scan_name

                if not fs_budget.is_dir(scan_path):
                    misses += 1
                    continue

                misses = 0
                if scan_name in self._scan_row_items:
                    continue  # already present; nothing to add

                if not added:
                    # First new row of this pass - make sure sample names are
                    # current before we read them.
                    self.refresh_log_csv_for_new_scan()

                self._add_scan_row(scan_path)
                added.append(scan_name)
                print(f"Added scan: {scan_name}")
        except fs_budget.FsBudgetCancelled:
            print("Add new scans cancelled.")
        finally:
            self.treeWidget_fileStructure.setUpdatesEnabled(True)

        self.treeWidget_fileStructure.sortItems(0, Qt.AscendingOrder)

        if added:
            self.save_tree_to_csv()
            self.save_scan_bad_list()

        self._report_add_new_scans(added, hit_cap, start_num)


    def _report_add_new_scans(self, added, hit_cap, start_num):
        """Tell the user what happened, and why the search stopped."""
        if not added:
            QtWidgets.QMessageBox.information(
                self, "No new scans",
                f"No new scans found after S{start_num:04d}.",
            )
            return

        span = added[0] if len(added) == 1 else f"{added[0]}-{added[-1]}"
        if hit_cap:
            tail = (f"\n\nStopped at the {MAX_NEW_SCANS_PER_PASS}-scan limit for one "
                    "pass - run it again to continue.")
        else:
            tail = "\n\nNo further scans found."

        QtWidgets.QMessageBox.information(
            self, "Added new scans",
            f"Added {len(added)} new scan(s) ({span})." + tail,
        )


    def refresh_from_recon_log(self):
        """
        Refresh scans listed in recon_completed.csv, newest entry first.

        Stops at the first scan that turns out to have no recon files beyond
        the ones already in the tree. That early exit is intentional: the log
        is append-ordered, so once a scan has nothing new, the older ones
        below it are assumed to be up to date too. A completed reconstruction
        that produced no new file therefore halts the sweep - that is the
        requested behaviour, not a bug.

        Each scan folder is read exactly once: the row is rebuilt and the
        before/after recon sets are compared, rather than scanning once to
        diff and again to rebuild.
        """
        if self.base_path is None:
            return

        log_path = self.base_path / RECON_LOG_FILENAME
        if not fs_budget.exists(log_path):
            QtWidgets.QMessageBox.warning(
                self, "No reconstruction log found",
                f"No reconstruction log found at:\n{log_path}\n\n"
                "This file is written by the reconstruction script, one scan "
                "name per line. Without it, use 'Add new scans' or a full read "
                "of the file structure instead.",
            )
            return

        try:
            fs_budget.charge_data_read(log_path)
            with open(log_path, "r") as f:
                lines = f.read().splitlines()
        except OSError as exc:
            QtWidgets.QMessageBox.warning(
                self, "Could not read reconstruction log", str(exc))
            return

        # One entry per completed reconstruction, so a scan with several param
        # folders appears several times. De-duplicate, newest first.
        ordered = []
        seen = set()
        for line in reversed(lines):
            scan_id = line.strip().split(",")[0].strip()
            if scan_id and scan_id not in seen:
                seen.add(scan_id)
                ordered.append(scan_id)

        if not ordered:
            QtWidgets.QMessageBox.information(
                self, "Reconstruction log is empty",
                f"No scan names found in:\n{log_path}",
            )
            return

        checked, updated, skipped, stopped_early = 0, [], 0, False

        fs_budget.BUDGET.reset_cancel()
        self.treeWidget_fileStructure.setUpdatesEnabled(False)
        try:
            for scan_id in ordered:
                scan_path = self.base_path / scan_id
                checked += 1

                # Snapshot what we already know BEFORE rebuilding the row,
                # because rebuilding discards this scan's bookkeeping.
                known = self._known_recon_files(scan_id)

                # Read the scan ONCE. Diffing first and then rebuilding would
                # enumerate the same folders twice.
                try:
                    if scan_id in self._scan_row_items:
                        self._refresh_scan_row_quiet(scan_path)
                    else:
                        self.refresh_log_csv_for_new_scan()
                        self._add_scan_row(scan_path)
                except OSError as exc:
                    # Logged but gone, or unreadable. Not the same thing as
                    # "nothing new", so do not stop the sweep on it.
                    skipped += 1
                    print(f"Skipping {scan_id}: {exc}")
                    continue

                if self._known_recon_files(scan_id) <= known:
                    stopped_early = True
                    break

                updated.append(scan_id)
                print(f"Refreshed from recon log: {scan_id}")
        except fs_budget.FsBudgetCancelled:
            print("Refresh from reconstruction log cancelled.")
        finally:
            self.treeWidget_fileStructure.setUpdatesEnabled(True)

        self.treeWidget_fileStructure.sortItems(0, Qt.AscendingOrder)

        if updated:
            self.save_tree_to_csv()
            self.save_scan_bad_list()

        reason = ("Stopped at the first scan with no new files."
                  if stopped_early else
                  "Reached the end of the reconstruction log.")
        skipped_note = (f"\nSkipped {skipped} unreadable scan folder(s)."
                        if skipped else "")
        QtWidgets.QMessageBox.information(
            self, "Refresh from reconstruction log",
            f"Checked {checked} scan(s), updated {len(updated)}."
            f"{skipped_note}\n\n{reason}",
        )


    def _known_recon_files(self, scan_name: str):
        """Every recon file the tree currently knows about for one scan."""
        known = set()
        for recon_set in self._seen_recon_files.get(scan_name, {}).values():
            known |= recon_set
        return known


    def populate_tree_with_scans(self):
        """
        Depth-first population of the tree.
        """
        self._initialize_empty_data_containers()
        self.treeWidget_fileStructure.clear()

        if self.base_path is None:
            return

        self.load_log_csv()

        t0 = time.time()
        fs_budget.BUDGET.reset_cancel()
        fs_budget.BUDGET.reset_counters()

        # This walk is rate limited to protect the file server, so it runs for
        # minutes. Give it a real progress dialog with a working Cancel rather
        # than a window that looks hung.
        progress = QtWidgets.QProgressDialog(
            "Reading scan folders...", "Cancel", 0, 0, self)
        progress.setWindowTitle("Scanning the full tree")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        cancelled = False
        count = 0

        self.treeWidget_fileStructure.setUpdatesEnabled(False)
        try:
            for i, scan_path in enumerate(self.iter_scan_folders()):
                if ((i+1) % 30 == 0):
                    self.treeWidget_fileStructure.setUpdatesEnabled(True)
                if i == 5:
                    self.treeWidget_fileStructure.resizeColumnToContents(0)
                    self.treeWidget_fileStructure.resizeColumnToContents(2)

                if progress.wasCanceled():
                    # Makes the next rate-limited call raise, so we stop even
                    # if we are mid-way through one scan's folders.
                    fs_budget.BUDGET.cancel()
                    cancelled = True
                    break

                print(f"Processing {scan_path.name}")

                self._add_scan_row(scan_path)
                count += 1

                # Keep UI responsive
                if ((i+1) % 30 == 0):
                    progress.setLabelText(
                        f"Read {count} scan folders...\n"
                        f"{fs_budget.BUDGET.summary()}")
                    QtWidgets.QApplication.processEvents()
                    self.treeWidget_fileStructure.setUpdatesEnabled(False)
        except fs_budget.FsBudgetCancelled:
            cancelled = True
        finally:
            self.treeWidget_fileStructure.setUpdatesEnabled(True)
            progress.close()

        QtWidgets.QApplication.processEvents()

        self.treeWidget_fileStructure.resizeColumnToContents(0)
        self.treeWidget_fileStructure.resizeColumnToContents(2)
        # self.treeWidget_fileStructure.setUpdatesEnabled(False)
        self.save_tree_to_csv()
        self.save_scan_bad_list()
        print(time.time() - t0, 's')
        print(fs_budget.BUDGET.summary())

        if cancelled:
            QtWidgets.QMessageBox.information(
                self, "Scan cancelled",
                f"Stopped after reading {count} scan folder(s).\n\n"
                "The partial tree has been saved to the cache; use "
                "'Add new scans' or run the full read again to continue.",
            )

        self._set_scan_watcher_ui('stopped')


    # ------------------------------------------------------------------
    # tree cache (save/load)
    # ------------------------------------------------------------------

    def on_save_tree_clicked(self):
        if not self._seen_scans:
            return
        self.save_tree_to_csv()

    def on_load_tree_clicked(self):
        self.load_tree_from_csv()

    def save_tree_to_csv(self):
        """
        Flatten the current tree state to a long-format CSV (one row per
        scan/param-folder/recon-file triple) in base_path, so it can be
        reloaded later without re-walking the filesystem.
        """
        if self.base_path is None:
            return

        rows = []
        for scan_name in sorted(self._seen_scans):
            row_item = self._scan_row_items.get(scan_name)
            if row_item is None:
                continue

            scan_goodness = row_item.data(0, Qt.UserRole + 1) or 'unknown'
            sample_name = row_item.text(3)
            current_param = row_item.data(1, Qt.UserRole)
            current_recon = row_item.data(2, Qt.UserRole)

            param_folders = sorted(self._seen_param_folders.get(scan_name, set()))

            if not param_folders:
                rows.append({
                    'scan_name': scan_name,
                    'scan_goodness': scan_goodness,
                    'sample_name': sample_name,
                    'param_folder': '',
                    'is_current_param': 0,
                    'recon_file': '',
                    'is_current_recon': 0,
                })
                continue

            for param_path in param_folders:
                is_current_param = int(param_path == current_param)
                recon_files = sorted(
                    self._seen_recon_files.get(scan_name, {}).get(param_path.name, set()),
                    key=self._recon_sort_key,
                )

                if not recon_files:
                    rows.append({
                        'scan_name': scan_name,
                        'scan_goodness': scan_goodness,
                        'sample_name': sample_name,
                        'param_folder': param_path.name,
                        'is_current_param': is_current_param,
                        'recon_file': '',
                        'is_current_recon': 0,
                    })
                    continue

                for recon_file in recon_files:
                    rows.append({
                        'scan_name': scan_name,
                        'scan_goodness': scan_goodness,
                        'sample_name': sample_name,
                        'param_folder': param_path.name,
                        'is_current_param': is_current_param,
                        'recon_file': recon_file.name,
                        'is_current_recon': int(is_current_param and recon_file == current_recon),
                    })

        csv_path = self.base_path / TREE_CACHE_FILENAME
        frame = pd.DataFrame(rows, columns=[
            'scan_name', 'scan_goodness', 'sample_name',
            'param_folder', 'is_current_param',
            'recon_file', 'is_current_recon',
        ])
        fs_budget.charge_write(csv_path)
        frame.to_csv(csv_path, index=False)
        print(f"Saved tree cache to {csv_path}")

    def load_tree_from_csv(self):
        """
        Rebuild the tree and its bookkeeping dicts purely from the CSV
        cache — no filesystem access beyond reading the CSV itself.
        """
        if self.base_path is None:
            return

        csv_path = self.base_path / TREE_CACHE_FILENAME
        if not fs_budget.exists(csv_path):
            QtWidgets.QMessageBox.warning(
                self, "No tree cache found",
                f"No tree cache file found at:\n{csv_path}\n\nUse 'Populate tree' or 'Save Tree' first.",
            )
            return

        try:
            fs_budget.charge_data_read(csv_path)
            df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Failed to load tree cache", str(exc))
            return

        self.load_log_csv()

        self._initialize_empty_data_containers()
        self.treeWidget_fileStructure.clear()
        self.treeWidget_fileStructure.setUpdatesEnabled(False)

        for scan_name, scan_rows in df.groupby('scan_name', sort=True):
            scan_path = self.base_path / scan_name
            self._seen_scans.add(scan_name)
            self._seen_param_folders.setdefault(scan_name, set())
            self._seen_recon_files.setdefault(scan_name, {})

            first = scan_rows.iloc[0]
            scan_goodness = first['scan_goodness'] or 'unknown'
            # Prefer the log csv over whatever was cached when the tree was saved
            sample_name = self.get_log_csv_sample_name(scan_name) or first['sample_name']

            row_item = QtWidgets.QTreeWidgetItem(self.treeWidget_fileStructure)
            self._scan_row_items[scan_name] = row_item
            self.add_to_tree(row_item, 0, scan_path)
            row_item.setData(0, Qt.UserRole + 1, scan_goodness)
            self.apply_scan_goodness_style(row_item, scan_goodness)

            current_param_path = None
            current_recon_path = None

            for _, r in scan_rows.iterrows():
                if not r['param_folder']:
                    continue
                param_path = scan_path / r['param_folder']
                self._seen_param_folders[scan_name].add(param_path)
                self._seen_recon_files[scan_name].setdefault(r['param_folder'], set())

                if r['is_current_param'] == '1':
                    current_param_path = param_path

                if r['recon_file']:
                    recon_path = param_path / r['recon_file']
                    self._seen_recon_files[scan_name][r['param_folder']].add(recon_path)
                    if r['is_current_recon'] == '1':
                        current_recon_path = recon_path

            if current_param_path is not None:
                self.add_to_tree(row_item, 1, current_param_path)
            else:
                row_item.setText(1, "—")
                row_item.setData(1, Qt.ToolTipRole, "No parameter folder found")

            if current_recon_path is not None:
                self.add_to_tree(row_item, 2, current_recon_path)
            else:
                row_item.setText(2, "—")
                row_item.setData(2, Qt.ToolTipRole, "No recon file found")

            if sample_name:
                row_item.setText(3, sample_name)
                row_item.setData(3, Qt.ToolTipRole, sample_name)
            else:
                row_item.setText(3, "—")
                row_item.setData(3, Qt.ToolTipRole, "Sample name not found")

        self.treeWidget_fileStructure.setUpdatesEnabled(True)
        self.treeWidget_fileStructure.resizeColumnToContents(0)
        self.treeWidget_fileStructure.resizeColumnToContents(2)
        self.treeWidget_fileStructure.sortItems(0, Qt.AscendingOrder)
        self.save_scan_bad_list()
        self._set_scan_watcher_ui('stopped')
        print(f"Loaded tree cache from {csv_path}")


    _PARAM_MTIME_TTL_S = 30.0

    def _param_mtimes(self, scan_name: str, folders):
        """
        {param_path: mtime} for the given param folders of one scan.

        One stat() per folder, cached for _PARAM_MTIME_TTL_S so holding , or .
        does not re-stat. Unreadable folders get mtime 0 (sort as oldest).
        """
        folders = set(folders)
        now = time.monotonic()
        cached = self._param_mtime_cache.get(scan_name)
        if cached and now - cached[0] < self._PARAM_MTIME_TTL_S and set(cached[1]) == folders:
            return cached[1]
        mtimes = {}
        for p in folders:
            try:
                mtimes[p] = fs_budget.stat(p).st_mtime
            except OSError:
                mtimes[p] = 0.0
        self._param_mtime_cache[scan_name] = (now, mtimes)
        return mtimes

    def _param_folders_by_mtime(self, scan_name: str, folders=None):
        """
        This scan's param folders, newest edit first.

        Ties fall back to name order (also newest-name first). A single folder
        needs no stat() at all.
        """
        if folders is None:
            folders = self._seen_param_folders.get(scan_name, set())
        folders = list(folders)
        if len(folders) <= 1:
            return folders
        mtimes = self._param_mtimes(scan_name, folders)
        return sorted(folders, key=lambda p: (mtimes.get(p, 0.0), p.name), reverse=True)

    def _pick_current_param(self, scan_name: str, folders=None):
        """
        Newest param folder that holds a recon .h5; if none has one, the
        newest folder overall. None if there are no folders.
        """
        ordered = self._param_folders_by_mtime(scan_name, folders)
        if not ordered:
            return None
        recons = self._seen_recon_files.get(scan_name, {})
        for p in ordered:
            if recons.get(p.name):
                return p
        return ordered[0]


    def _add_param_folder(self, scan_name: str, param_path: Path):
        """Register a param folder under a scan."""
        self._seen_param_folders[scan_name].add(param_path)
        self._seen_recon_files[scan_name].setdefault(param_path.name, set())


    def _add_scan_row(self, scan_path: Path):
        """
        Add one row to the tree for a single scan and track all param folders and recon files.
        """
        # Create the tree row
        row_item = QtWidgets.QTreeWidgetItem(self.treeWidget_fileStructure)
        self._scan_row_items[scan_path.name] = row_item
        self._populate_scan_row(row_item, scan_path)


    def _confirm_delete(self, header_text: str, paths: list, relative_to: Path = None) -> bool:
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Confirm Deletion")
        layout = QtWidgets.QVBoxLayout(dlg)

        layout.addWidget(QtWidgets.QLabel(header_text))

        file_list = QtWidgets.QTextEdit()
        file_list.setReadOnly(True)
        file_list.setMaximumHeight(400)
        file_list.setLineWrapMode(QtWidgets.QTextEdit.NoWrap)
        file_list.setMinimumWidth(800)
        lines = [
            str(p.relative_to(relative_to)) if relative_to else p.name
            for p in paths
        ]
        file_list.setPlainText("\n".join(lines))
        layout.addWidget(file_list)

        btn_row = QtWidgets.QHBoxLayout()

        delete_btn = QtWidgets.QPushButton("Delete")
        delete_btn.setStyleSheet("background-color: red; color: white; padding: 4px 16px;")
        delete_btn.setAutoDefault(False)
        delete_btn.setDefault(False)
        delete_btn.clicked.connect(dlg.accept)

        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.setStyleSheet("background-color: green; color: white; padding: 4px 16px;")
        cancel_btn.setDefault(True)
        cancel_btn.setAutoDefault(True)
        cancel_btn.clicked.connect(dlg.reject)

        btn_row.addWidget(delete_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        cancel_btn.setFocus()
        return dlg.exec_() == QtWidgets.QDialog.Accepted

    def _build_intermediate_delete_list(self, param_path: Path) -> list:
        """
        Return a list of Paths for all intermediate reconstructions in param_path.
        The highest-iteration recon_NiterN.h5 is kept; all others and their
        derived files (comboBox items containing XXX but not recon_Niter) are deleted.
        """
        # Step 1: find all recon_NiterN.h5 files and their iteration numbers.
        # One directory read serves both steps below.
        existing_names = {e.name for e in fs_budget.scandir(param_path)}

        niter_map = {}  # int -> Path
        for name in existing_names:
            if not (name.startswith("recon_Niter") and name.endswith(".h5")):
                continue
            token = name[len("recon_Niter"):-len(".h5")].split("_", 1)[0]
            if token.isdigit():
                niter_map[int(token)] = param_path / name

        if not niter_map:
            return []

        max_niter = max(niter_map)
        niters_to_delete = [n for n in niter_map if n != max_niter]
        delete_paths = [niter_map[n] for n in niters_to_delete]

        # Step 2: derived files from comboBox options containing XXX
        for i in range(self.comboBox_imageChoice.count()):
            option = self.comboBox_imageChoice.itemText(i)
            if "recon_Niter" in option:
                continue  # base recon files — already handled above
            if "XXX" not in option:
                continue
            for n in niters_to_delete:
                candidate = option.replace("XXX", str(n))
                # Membership test against the listing we already paid for,
                # rather than one exists() per option per iteration.
                if candidate in existing_names:
                    delete_paths.append(param_path / candidate)

        return delete_paths

    def _delete_intermediate_recons(self, scan_name: str, param_path: Path):
        delete_paths = self._build_intermediate_delete_list(param_path)
        if not delete_paths:
            QtWidgets.QMessageBox.information(self, "Nothing to delete",
                "No intermediate reconstructions found.")
            return
        if not self._confirm_delete(f"Delete files:\n{param_path}", delete_paths):
            return
        for p in delete_paths:
            fs_budget.charge_write(p)
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        # Remove deleted recon files from tracker
        deleted_names = {p for p in delete_paths}
        current = self._seen_recon_files[scan_name].get(param_path.name, set())
        self._seen_recon_files[scan_name][param_path.name] = current - deleted_names

    def _collect_all_intermediate_delete_paths(self, first_num: int, last_num: int) -> list:
        """Collect intermediate recon files for every param folder across a scan range."""
        all_paths = []
        for n in range(min(first_num, last_num), max(first_num, last_num) + 1):
            scan_path = self.base_path / f"S{n:04d}"
            # One directory read; a missing or unreadable folder just raises,
            # which saves the separate exists() check.
            try:
                subdirs = sorted(Path(e.path)
                                 for e in fs_budget.scandir(scan_path) if e.is_dir())
            except OSError:
                continue
            for param_path in subdirs:
                all_paths.extend(self._build_intermediate_delete_list(param_path))
        return all_paths

    def _build_empty_delete_plan(self, first_num: int, last_num: int) -> list:
        """
        Plan the removal of param folders that hold no recon (.h5) file across a scan range.

        Returns a list of dicts, one per affected scan:
            {'scan_name', 'scan_path', 'param_paths', 'delete_scan'}
        'delete_scan' is True when the scan is left with no param folders at all.
        """
        plan = []
        for n in range(min(first_num, last_num), max(first_num, last_num) + 1):
            scan_path = self.base_path / f"S{n:04d}"
            # One directory read; a missing or unreadable folder just raises.
            try:
                subdirs = sorted(Path(e.path)
                                 for e in fs_budget.scandir(scan_path) if e.is_dir())
            except OSError:
                continue

            empty_params = []
            for param_path in subdirs:
                try:
                    has_recon = any(e.name.endswith(".h5")
                                    for e in fs_budget.scandir(param_path))
                except OSError:
                    continue
                if not has_recon:
                    empty_params.append(param_path)

            delete_scan = len(empty_params) == len(subdirs)
            if not empty_params and not delete_scan:
                continue
            plan.append({
                'scan_name': scan_path.name,
                'scan_path': scan_path,
                'param_paths': empty_params,
                'delete_scan': delete_scan,
            })
        return plan

    def _collect_all_empty_delete_paths(self, first_num: int, last_num: int) -> list:
        """Collect empty param folders (and emptied scan folders) across a scan range."""
        self._empty_delete_plan = self._build_empty_delete_plan(first_num, last_num)
        all_paths = []
        for entry in self._empty_delete_plan:
            all_paths.extend(entry['param_paths'])
            if entry['delete_scan']:
                all_paths.append(entry['scan_path'])
        return all_paths

    def _apply_empty_deletions(self, first_num: int, last_num: int, all_paths: list):
        """Delete the folders planned by the most recent _collect_all_empty_delete_paths call."""
        for entry in getattr(self, '_empty_delete_plan', []):
            scan_name = entry['scan_name']

            for param_path in entry['param_paths']:
                # One op instead of exists() + rmtree(). Real errors still
                # propagate; only "already gone" is swallowed.
                fs_budget.charge_write(param_path)
                try:
                    shutil.rmtree(param_path)
                except FileNotFoundError:
                    pass
                if scan_name in self._seen_param_folders:
                    self._seen_param_folders[scan_name].discard(param_path)
                if scan_name in self._seen_recon_files:
                    self._seen_recon_files[scan_name].pop(param_path.name, None)

            if entry['delete_scan']:
                fs_budget.charge_write(entry['scan_path'])
                try:
                    shutil.rmtree(entry['scan_path'])
                except FileNotFoundError:
                    pass
                row_item = self._scan_row_items.get(scan_name)
                if row_item is not None:
                    self._remove_scan_row(scan_name, row_item)
                else:
                    self._seen_scans.discard(scan_name)
                    self._seen_param_folders.pop(scan_name, None)
                    self._seen_recon_files.pop(scan_name, None)
            elif scan_name in self._scan_row_items:
                # Row may still point at a folder that is now gone, so rebuild it
                self._seen_param_folders.pop(scan_name, None)
                self._seen_recon_files.pop(scan_name, None)
                self._refresh_scan_row(entry['scan_path'])

        self._empty_delete_plan = []

    def _build_pattern_delete_plan(self, first_num: int, last_num: int, pattern: str) -> list:
        """
        Plan the removal of the param folder named `pattern` from every scan in a range.

        Returns a list of dicts, one per affected scan:
            {'scan_name', 'scan_path', 'param_paths', 'delete_scan'}
        'delete_scan' is True when the scan is left with no param folders at all.
        """
        plan = []
        for n in range(min(first_num, last_num), max(first_num, last_num) + 1):
            scan_path = self.base_path / f"S{n:04d}"
            # One directory read; a missing or unreadable folder just raises.
            try:
                subdirs = sorted(Path(e.path)
                                 for e in fs_budget.scandir(scan_path) if e.is_dir())
            except OSError:
                continue

            matches = [d for d in subdirs if d.name == pattern]
            if not matches:
                continue

            delete_scan = len(matches) == len(subdirs)
            plan.append({
                'scan_name': scan_path.name,
                'scan_path': scan_path,
                'param_paths': matches,
                'delete_scan': delete_scan,
            })
        return plan

    def _collect_all_pattern_delete_paths(self, first_num: int, last_num: int, pattern: str) -> list:
        """Collect the matching param folders (and emptied scan folders) across a scan range."""
        self._pattern_delete_plan = self._build_pattern_delete_plan(first_num, last_num, pattern)
        all_paths = []
        for entry in self._pattern_delete_plan:
            all_paths.extend(entry['param_paths'])
            if entry['delete_scan']:
                all_paths.append(entry['scan_path'])
        return all_paths

    def _apply_pattern_deletions(self, first_num: int, last_num: int, all_paths: list):
        """Delete the folders planned by the most recent _collect_all_pattern_delete_paths call."""
        for entry in getattr(self, '_pattern_delete_plan', []):
            scan_name = entry['scan_name']

            for param_path in entry['param_paths']:
                # One op instead of exists() + rmtree(). Real errors still
                # propagate; only "already gone" is swallowed.
                fs_budget.charge_write(param_path)
                try:
                    shutil.rmtree(param_path)
                except FileNotFoundError:
                    pass
                if scan_name in self._seen_param_folders:
                    self._seen_param_folders[scan_name].discard(param_path)
                if scan_name in self._seen_recon_files:
                    self._seen_recon_files[scan_name].pop(param_path.name, None)

            if entry['delete_scan']:
                fs_budget.charge_write(entry['scan_path'])
                try:
                    shutil.rmtree(entry['scan_path'])
                except FileNotFoundError:
                    pass
                row_item = self._scan_row_items.get(scan_name)
                if row_item is not None:
                    self._remove_scan_row(scan_name, row_item)
                else:
                    self._seen_scans.discard(scan_name)
                    self._seen_param_folders.pop(scan_name, None)
                    self._seen_recon_files.pop(scan_name, None)
            elif scan_name in self._scan_row_items:
                # Row may still point at a folder that is now gone, so rebuild it
                self._seen_param_folders.pop(scan_name, None)
                self._seen_recon_files.pop(scan_name, None)
                self._refresh_scan_row(entry['scan_path'])

        self._pattern_delete_plan = []

    def _apply_intermediate_deletions(self, first_num: int, last_num: int, all_paths: list):
        """Unlink every collected intermediate recon file and update the trackers."""
        for p in all_paths:
            fs_budget.charge_write(p)
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        deleted_set = set(all_paths)
        lo, hi = min(first_num, last_num), max(first_num, last_num)
        for n in range(lo, hi + 1):
            sname = f"S{n:04d}"
            if sname in self._seen_recon_files:
                for pname in self._seen_recon_files[sname]:
                    self._seen_recon_files[sname][pname] -= deleted_set

    def show_delete_recons_tool(self):
        """Ask which range delete tool to run, then open it."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Delete Reconstructions")
        layout = QtWidgets.QVBoxLayout(dlg)

        layout.addWidget(QtWidgets.QLabel(
            "Delete intermediate: remove all but the last iteration in every parameter folder.\n"
            "Delete empty: remove parameter folders with no recon file, and scans left with none.\n"
            "Delete parameter folder pattern: remove the same-named parameter folder from every scan in range."))

        btn_row = QtWidgets.QHBoxLayout()
        intermediate_btn = QtWidgets.QPushButton("Delete intermediate")
        intermediate_btn.setStyleSheet("background-color: red; color: white; padding: 4px 16px;")
        intermediate_btn.setAutoDefault(False)
        intermediate_btn.setDefault(False)
        intermediate_btn.clicked.connect(lambda: (dlg.accept(), self.show_delete_intermediate_tool()))

        empty_btn = QtWidgets.QPushButton("Delete empty")
        empty_btn.setStyleSheet("background-color: red; color: white; padding: 4px 16px;")
        empty_btn.setAutoDefault(False)
        empty_btn.setDefault(False)
        empty_btn.clicked.connect(lambda: (dlg.accept(), self.show_delete_empty_tool()))

        pattern_btn = QtWidgets.QPushButton("Delete parameter folder pattern")
        pattern_btn.setStyleSheet("background-color: red; color: white; padding: 4px 16px;")
        pattern_btn.setAutoDefault(False)
        pattern_btn.setDefault(False)
        pattern_btn.clicked.connect(lambda: (dlg.accept(), self.show_delete_pattern_tool()))

        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.setStyleSheet("background-color: green; color: white; padding: 4px 16px;")
        cancel_btn.setDefault(True)
        cancel_btn.setAutoDefault(True)
        cancel_btn.clicked.connect(dlg.reject)

        btn_row.addWidget(intermediate_btn)
        btn_row.addWidget(empty_btn)
        btn_row.addWidget(pattern_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        cancel_btn.setFocus()
        dlg.exec()

    def show_delete_intermediate_tool(self):
        """Open a dialog to delete intermediate reconstructions across a scan range."""
        self._show_delete_range_tool(
            "Delete Intermediate Reconstructions",
            self._collect_all_intermediate_delete_paths,
            self._apply_intermediate_deletions,
            "No intermediate reconstructions found in the given range.",
        )

    def show_delete_empty_tool(self):
        """Open a dialog to delete empty parameter folders across a scan range."""
        self._show_delete_range_tool(
            "Delete Empty Parameter Folders",
            self._collect_all_empty_delete_paths,
            self._apply_empty_deletions,
            "No empty parameter folders found in the given range.",
        )

    def show_delete_pattern_tool(self):
        """Open a dialog to delete a same-named parameter folder across a scan range."""
        default_pattern = ""
        item = self.treeWidget_fileStructure.currentItem()
        if item is not None:
            param_path = item.data(1, Qt.UserRole)
            if param_path is not None:
                default_pattern = Path(param_path).name

        max_scan_num = 0
        for scan_name in self._seen_scans:
            if len(scan_name) == 5 and scan_name.startswith("S") and scan_name[1:].isdigit():
                max_scan_num = max(max_scan_num, int(scan_name[1:]))

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Delete Parameter Folder Pattern")
        layout = QtWidgets.QVBoxLayout(dlg)

        layout.addWidget(QtWidgets.QLabel("Parameter folder name to delete from every scan in range:"))
        pattern_edit = QtWidgets.QLineEdit(default_pattern)
        layout.addWidget(pattern_edit)

        layout.addWidget(QtWidgets.QLabel("First scan in range:"))
        combo_first = QtWidgets.QComboBox()
        combo_first.setEditable(True)
        for idx in range(1, 11):
            combo_first.addItem(f"S{max_scan_num + idx:04d}")
        layout.addWidget(combo_first)

        layout.addWidget(QtWidgets.QLabel("Last scan in range:"))
        combo_last = QtWidgets.QComboBox()
        combo_last.setEditable(True)
        for idx in range(1, 11):
            combo_last.addItem(f"S{max_scan_num + idx:04d}")
        layout.addWidget(combo_last)

        btn_row = QtWidgets.QHBoxLayout()
        confirm_btn = QtWidgets.QPushButton("Confirm files")
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(confirm_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        def parse_scan(text):
            t = text.strip()
            if len(t) == 5 and t.startswith("S") and t[1:].isdigit():
                return int(t[1:])
            return None

        def on_confirm():
            pattern = pattern_edit.text().strip()
            if not pattern:
                QtWidgets.QMessageBox.warning(dlg, "Invalid Pattern",
                    "Enter the parameter folder name to delete.")
                return

            first_text = combo_first.currentText().strip()
            last_text = combo_last.currentText().strip()
            first_num = parse_scan(first_text)
            last_num = parse_scan(last_text)
            if first_num is None:
                QtWidgets.QMessageBox.warning(dlg, "Invalid Format",
                    f"Invalid scan name: {first_text}\nExpected: S#### (e.g., S0042)")
                return
            if last_num is None:
                QtWidgets.QMessageBox.warning(dlg, "Invalid Format",
                    f"Invalid scan name: {last_text}\nExpected: S#### (e.g., S0042)")
                return

            all_paths = self._collect_all_pattern_delete_paths(first_num, last_num, pattern)
            if not all_paths:
                QtWidgets.QMessageBox.information(dlg, "Nothing to delete",
                    f"No parameter folder named '{pattern}' found in the given range.")
                return

            header = f"Delete parameter folder '{pattern}' from range:\n{first_text}\n{last_text}"
            if not self._confirm_delete(header, all_paths, relative_to=self.base_path):
                return

            self._apply_pattern_deletions(first_num, last_num, all_paths)

            dlg.accept()

        confirm_btn.clicked.connect(on_confirm)
        dlg.resize(380, 220)
        dlg.exec()

    def _show_delete_range_tool(self, window_title, collect_fn, delete_fn, nothing_msg):
        """
        Shared scan-range delete dialog: pick a range, review every path, then delete.

        collect_fn(first_num, last_num) -> list of Paths to show and delete
        delete_fn(first_num, last_num, all_paths) performs the deletion and tracker cleanup
        """
        max_scan_num = 0
        for scan_name in self._seen_scans:
            if len(scan_name) == 5 and scan_name.startswith("S") and scan_name[1:].isdigit():
                max_scan_num = max(max_scan_num, int(scan_name[1:]))

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(window_title)
        layout = QtWidgets.QVBoxLayout(dlg)

        layout.addWidget(QtWidgets.QLabel("First scan in range:"))
        combo_first = QtWidgets.QComboBox()
        combo_first.setEditable(True)
        for idx in range(1, 11):
            combo_first.addItem(f"S{max_scan_num + idx:04d}")
        layout.addWidget(combo_first)

        layout.addWidget(QtWidgets.QLabel("Last scan in range:"))
        combo_last = QtWidgets.QComboBox()
        combo_last.setEditable(True)
        for idx in range(1, 11):
            combo_last.addItem(f"S{max_scan_num + idx:04d}")
        layout.addWidget(combo_last)

        btn_row = QtWidgets.QHBoxLayout()
        confirm_btn = QtWidgets.QPushButton("Confirm files")
        cancel_btn = QtWidgets.QPushButton("Cancel")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(confirm_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        def parse_scan(text):
            t = text.strip()
            if len(t) == 5 and t.startswith("S") and t[1:].isdigit():
                return int(t[1:])
            return None

        def on_confirm():
            first_text = combo_first.currentText().strip()
            last_text = combo_last.currentText().strip()
            first_num = parse_scan(first_text)
            last_num = parse_scan(last_text)
            if first_num is None:
                QtWidgets.QMessageBox.warning(dlg, "Invalid Format",
                    f"Invalid scan name: {first_text}\nExpected: S#### (e.g., S0042)")
                return
            if last_num is None:
                QtWidgets.QMessageBox.warning(dlg, "Invalid Format",
                    f"Invalid scan name: {last_text}\nExpected: S#### (e.g., S0042)")
                return

            all_paths = collect_fn(first_num, last_num)
            if not all_paths:
                QtWidgets.QMessageBox.information(dlg, "Nothing to delete", nothing_msg)
                return

            header = f"Delete files range:\n{first_text}\n{last_text}"
            if not self._confirm_delete(header, all_paths, relative_to=self.base_path):
                return

            delete_fn(first_num, last_num, all_paths)

            dlg.accept()

        confirm_btn.clicked.connect(on_confirm)
        dlg.resize(380, 180)
        dlg.exec()

    def _delete_scan_folder(self, scan_name: str, scan_path: Path, item: QtWidgets.QTreeWidgetItem):
        if not self._confirm_delete(f"Delete files:\n{scan_path.parent}", [scan_path]):
            return
        fs_budget.charge_write(scan_path)
        shutil.rmtree(scan_path)
        self._remove_scan_row(scan_name, item)

    def _delete_param_folder(self, scan_name: str, param_path: Path, item: QtWidgets.QTreeWidgetItem):
        if not self._confirm_delete(f"Delete files:\n{param_path.parent}", [param_path]):
            return
        fs_budget.charge_write(param_path)
        shutil.rmtree(param_path)
        # Clean up trackers
        self._seen_param_folders[scan_name].discard(param_path)
        self._seen_recon_files[scan_name].pop(param_path.name, None)
        # Update the tree row
        self._param_mtime_cache.pop(scan_name, None)
        new_current = self._pick_current_param(scan_name)
        if new_current is not None:
            self._switch_param_folder(item, scan_name, new_current)
        else:
            item.setText(1, "—")
            item.setData(1, Qt.UserRole, None)
            item.setData(1, Qt.ToolTipRole, "No parameter folder found")
            item.setText(2, "—")
            item.setData(2, Qt.UserRole, None)
            item.setData(2, Qt.ToolTipRole, "No recon file found")

    def _remove_scan_row(self, scan_name: str, row_item: QtWidgets.QTreeWidgetItem):
        # Col 0: remove from tree widget
        index = self.treeWidget_fileStructure.indexOfTopLevelItem(row_item)
        if index != -1:
            self.treeWidget_fileStructure.takeTopLevelItem(index)
        # Col 0: scan_row_items + seen_scans
        self._scan_row_items.pop(scan_name, None)
        self._seen_scans.discard(scan_name)
        # Col 1: param folders
        self._seen_param_folders.pop(scan_name, None)
        # Col 2: recon files
        self._seen_recon_files.pop(scan_name, None)

    def _refresh_scan_row_quiet(self, scan_path: Path):
        """
        Rebuild one scan row, leaving the sort order and selection alone.

        This is the body a bulk loop wants: sorting the whole tree and
        stealing the selection once per scan is both slow and jarring, so
        callers that refresh many rows sort once when they are done.
        """
        row_item = self._scan_row_items.get(scan_path.name)
        if row_item is not None:
            self._remove_scan_row(scan_path.name, row_item)

        self._add_scan_row(scan_path)

    def _refresh_scan_row(self, scan_path: Path):
        """
        Replace an existing scan row with a fresh one, then sort and select it.
        """
        self._refresh_scan_row_quiet(scan_path)

        # Optionally sort by scan name (or keep your custom order)
        self.treeWidget_fileStructure.sortItems(0, Qt.AscendingOrder)

        # Make sure the new row is selected
        row_item = self._scan_row_items.get(scan_path.name)
        if row_item is not None:
            self.treeWidget_fileStructure.setCurrentItem(row_item)


    def _populate_scan_row(self, row_item: QtWidgets.QTreeWidgetItem, scan_path: Path):
        self.add_to_tree(row_item, 0, scan_path)

        # Initialize nested storage
        self._seen_scans.add(scan_path.name)
        self._seen_param_folders.setdefault(scan_path.name, set())
        self._seen_recon_files.setdefault(scan_path.name, {})

        # ---- Find all param folders ----
        recent_param, all_param = self.find_recent_folder(scan_path)
        row_item.setData(0, Qt.UserRole + 1, self.scan_goodness)  # store it
        self.apply_scan_goodness_style(row_item, self.scan_goodness)

        if recent_param is not None:
            # Store all param folders and their recon files. Every folder is
            # read once here, so we know which ones hold an .h5 for free.
            all_param = [p for p in all_param if p is not None]
            for param_path in all_param:
                self._add_param_folder(scan_path.name, param_path)
                all_recon = self.get_latest_recon_file(param_path, get_all_instead=True)
                for recon_file in all_recon or ():
                    self._seen_recon_files[scan_path.name][param_path.name].add(recon_file)

            # Current = newest-edited folder with a recon .h5, else newest.
            # Costs one stat() per param folder when there is more than one.
            recent_param = self._pick_current_param(scan_path.name, all_param)

            # Display the current param folder (column 1)
            self._add_param_row(row_item, scan_path.name, recent_param,
                                h5_paths=list(self._seen_recon_files[scan_path.name][recent_param.name]))
        else:
            row_item.setText(1, "—")
            row_item.setText(2, "—")
            row_item.setData(1, Qt.ToolTipRole, "No parameter folder found")
            row_item.setData(2, Qt.ToolTipRole, "No recon file found")

        # Column 3: sample name
        sample_name = self.get_sample_name_for_scan(scan_path)
        if sample_name is not None:
            row_item.setText(3, sample_name)
            row_item.setData(3, Qt.ToolTipRole, sample_name)
        else:
            row_item.setText(3, "—")
            row_item.setData(3, Qt.ToolTipRole, "Sample name not found")


    def _add_param_row(self, row_item: QtWidgets.QTreeWidgetItem, scan_name: str, param_path: Path,
                       h5_paths=None):
        """
        Populate column 1 for param folder and handle latest recon in column 2.

        Pass h5_paths when the folder was already read, to skip a second read.
        """
        # Column 1: param folder
        self.add_to_tree(row_item, 1, param_path)

        # ---- Find all recon files in this param folder ----
        if h5_paths is None:
            latest_recon, all_recon = self.get_latest_recon_file(param_path)
        elif h5_paths:
            latest_recon, all_recon = pick_latest_recon(h5_paths), h5_paths
        else:
            latest_recon, all_recon = None, None

        # Column 2: latest recon
        if latest_recon is not None:

            # Store all recon files
            for recon_file in all_recon:
                self._seen_recon_files[scan_name][param_path.name].add(recon_file)

            self._add_recon_row(row_item, scan_name, param_path, latest_recon)
        else:
            row_item.setText(2, "—")
            row_item.setData(2, Qt.ToolTipRole, "No recon file found")


    def _add_recon_row(self, row_item: QtWidgets.QTreeWidgetItem, scan_name: str, param_path: Path, recon_file: Path):
        """
        Populate column 2 with a recon file.
        """
        self.add_to_tree(row_item, 2, recon_file)


    # ------------------------------------------------------------------
    # handling base path
    # ------------------------------------------------------------------

    def set_base_path(self, path: Path):
        """
        Validate and set the base path.
        This is the single source of truth for updating self.base_path.
        """
        # abspath, not resolve(): resolve() walks the path on disk to follow
        # symlinks, which is an extra round trip we do not need here.
        path = Path(os.path.abspath(path.expanduser()))

        # One is_dir() covers both checks - a missing path is not a directory.
        if not fs_budget.is_dir(path):
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid path",
                f"Path is not a directory:\n{path}",
            )
            return False

        self.base_path = path
        self.lineEdit_basePath.setText(str(path))

        self.runtable_df = self.load_runtable()

        # The log csv lives next to the base path, so the old one no longer
        # applies. It is only re-read on populate/load tree, not here.
        self._clear_log_csv_state()
        self._set_log_csv_ui()

        self._set_scan_watcher_ui('gray')
        self.save_base_path()

        return True
    

    def on_base_path_entered(self):
        text = self.lineEdit_basePath.text().strip()
        if not text:
            return

        self.set_base_path(Path(text))


    def on_browse_base_path(self):
        start_dir = (
            str(self.base_path)
            if self.base_path is not None
            else str(Path.home())
        )

        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            "Select base path",
            start_dir,
            QtWidgets.QFileDialog.ShowDirsOnly
            | QtWidgets.QFileDialog.DontResolveSymlinks,
        )

        if not directory:
            return

        self.set_base_path(Path(directory))


# ------------------------------------------------------------------

def main():
    app = QtWidgets.QApplication(sys.argv)

    ui_path = Path(__file__).parent / "ptychi_file_browser.ui"
    if not ui_path.exists():
        raise FileNotFoundError(f"UI file not found: {ui_path}")

    window = PtychiReconBrowser(ui_path)
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
