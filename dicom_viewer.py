import os
from typing import Dict, List

import numpy as np
import pydicom
from pydicom import dcmread
from PIL import Image

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class DicomViewerQt(QMainWindow):
    """PySide6 を用いた CT / MRI DICOM ビューア"""

    def __init__(self) -> None:
        super().__init__()

        # ウインドウタイトル
        self.setWindowTitle("CT / MRI DICOM Viewer (PySide6)")

        # DICOM ボリューム (num_slices, H, W)
        self.volume: np.ndarray | None = None
        self.num_slices: int = 0
        self.height: int = 0
        self.width: int = 0

        # 表示パラメータ
        self.window_width: float = 400.0
        self.window_level: float = 40.0
        self.axial_index: int = 0
        self.reformat_index: int = 0
        self.orientation: str = "Sagittal"  # "Sagittal" or "Coronal"
        self.stretch_reformat: bool = True

        # matplotlib 図と Axes
        self.figure: Figure | None = None
        self.ax_axial = None
        self.ax_reformat = None
        self.axial_im = None
        self.reformat_im = None
        self.slice_line = None  # Axial 上に描く線

        # GUI 部品
        self.axial_slider: QSlider | None = None
        self.reformat_slider: QSlider | None = None
        self.ww_slider: QSlider | None = None
        self.wl_slider: QSlider | None = None
        self.orientation_combo: QComboBox | None = None
        self.canvas: FigureCanvas | None = None
        self.stretch_checkbox: QCheckBox | None = None

        # 画面構成を作成
        self._setup_ui()

    # -----------------------------
    # UI 構築
    # -----------------------------
    def _setup_ui(self) -> None:
        """メインウインドウ内のレイアウトとウィジェットを構築する"""

        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout()
        central.setLayout(main_layout)

        # 上部: DICOM フォルダ読み込みボタン
        top_layout = QHBoxLayout()
        main_layout.addLayout(top_layout)

        load_button = QPushButton("DICOM フォルダを開く")
        load_button.clicked.connect(self.on_load_folder)
        top_layout.addWidget(load_button)

        # 中央: matplotlib キャンバス (Axial / 再構成)
        self.figure = Figure(figsize=(8, 4))
        self.ax_axial = self.figure.add_subplot(1, 2, 1)
        self.ax_reformat = self.figure.add_subplot(1, 2, 2)

        self.ax_axial.set_title("Axial")
        self.ax_reformat.set_title("Sagittal / Coronal")

        # 初期表示用のダミー画像
        dummy = np.zeros((10, 10))
        self.axial_im = self.ax_axial.imshow(dummy, cmap="gray", vmin=0, vmax=255)
        self.reformat_im = self.ax_reformat.imshow(dummy, cmap="gray", vmin=0, vmax=255)
        self.ax_axial.axis("off")
        self.ax_reformat.axis("off")

        self.canvas = FigureCanvas(self.figure)
        main_layout.addWidget(self.canvas)

        # 下部: 各種スライダ等
        bottom_layout = QHBoxLayout()
        main_layout.addLayout(bottom_layout)

        # Axial スライススライダ
        axial_group = QGroupBox("Axial スライス")
        axial_layout = QVBoxLayout()
        axial_group.setLayout(axial_layout)
        bottom_layout.addWidget(axial_group)

        self.axial_slider = QSlider(Qt.Horizontal)
        self.axial_slider.setMinimum(0)
        self.axial_slider.setMaximum(0)
        self.axial_slider.setValue(0)
        self.axial_slider.valueChanged.connect(self.on_axial_changed)

        axial_label = QLabel("スライス番号")
        axial_layout.addWidget(axial_label)
        axial_layout.addWidget(self.axial_slider)

        # 再構成スライススライダ
        reform_group = QGroupBox("再構成スライス (Sagittal / Coronal)")
        reform_layout = QVBoxLayout()
        reform_group.setLayout(reform_layout)
        bottom_layout.addWidget(reform_group)

        self.reformat_slider = QSlider(Qt.Horizontal)
        self.reformat_slider.setMinimum(0)
        self.reformat_slider.setMaximum(0)
        self.reformat_slider.setValue(0)
        self.reformat_slider.valueChanged.connect(self.on_reformat_changed)

        reform_label = QLabel("位置インデックス")
        reform_layout.addWidget(reform_label)
        reform_layout.addWidget(self.reformat_slider)

        # Window 設定
        window_group = QGroupBox("Window 設定")
        window_layout = QVBoxLayout()
        window_group.setLayout(window_layout)
        bottom_layout.addWidget(window_group)

        self.ww_slider = QSlider(Qt.Horizontal)
        self.ww_slider.setMinimum(1)
        self.ww_slider.setMaximum(4000)
        self.ww_slider.setValue(int(self.window_width))
        self.ww_slider.valueChanged.connect(self.on_window_changed)

        self.wl_slider = QSlider(Qt.Horizontal)
        self.wl_slider.setMinimum(-1000)
        self.wl_slider.setMaximum(3000)
        self.wl_slider.setValue(int(self.window_level))
        self.wl_slider.valueChanged.connect(self.on_window_changed)

        ww_label = QLabel("Window Width")
        wl_label = QLabel("Window Level")
        window_layout.addWidget(ww_label)
        window_layout.addWidget(self.ww_slider)
        window_layout.addWidget(wl_label)
        window_layout.addWidget(self.wl_slider)

        # スライス面選択
        ori_group = QGroupBox("スライス面")
        ori_layout = QVBoxLayout()
        ori_group.setLayout(ori_layout)
        bottom_layout.addWidget(ori_group)

        self.orientation_combo = QComboBox()
        self.orientation_combo.addItems(["Sagittal", "Coronal"])
        self.orientation_combo.currentTextChanged.connect(self.on_orientation_changed)

        ori_layout.addWidget(QLabel("表示面"))
        ori_layout.addWidget(self.orientation_combo)
        self.stretch_checkbox = QCheckBox("再構成を正方形に引き伸ばす")
        self.stretch_checkbox.setChecked(True)
        self.stretch_checkbox.toggled.connect(self.on_stretch_toggled)
        ori_layout.addWidget(self.stretch_checkbox)

    # -----------------------------
    # DICOM 読み込み関連
    # -----------------------------
    def on_load_folder(self) -> None:
        """DICOM フォルダを選択して読み込む"""

        folder = QFileDialog.getExistingDirectory(self, "DICOM フォルダを選択")
        if not folder:
            return
        try:
            self.load_dicom_series(folder)
        except Exception as e:  # pragma: no cover - GUI error path
            QMessageBox.critical(self, "エラー", f"DICOM 読み込みに失敗した\n{e}")
            return

        self.setup_sliders()
        self.update_images()

    def load_dicom_series(self, folder: str) -> None:
        """フォルダ内の DICOM を読み込み, 最大枚数のシリーズを volume 化する"""

        # フォルダ内のファイル一覧を取得
        paths: List[str] = []
        for name in os.listdir(folder):
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                paths.append(full)

        if not paths:
            raise RuntimeError("フォルダ内にファイルが存在しない")

        dcm_list: List[pydicom.dataset.FileDataset] = []

        # 各ファイルを順に DICOM として読み込む
        for path in paths:
            try:
                ds = dcmread(path)
                dcm_list.append(ds)
            except Exception:
                # DICOM でないファイルは無視する
                pass

        if len(dcm_list) == 0:
            raise RuntimeError("DICOM ファイルが見つからない")

        # SeriesInstanceUID ごとにグループ化
        series_dict: Dict[str, List[pydicom.dataset.FileDataset]] = {}
        for ds in dcm_list:
            uid = getattr(ds, "SeriesInstanceUID", "unknown")
            series_dict.setdefault(uid, []).append(ds)

        # 枚数が最も多いシリーズを選択
        target_uid = max(series_dict.keys(), key=lambda k: len(series_dict[k]))
        series = series_dict[target_uid]

        # スライス位置でソート (ImagePositionPatient があれば z 方向を使用)
        def get_slice_pos(ds: pydicom.dataset.FileDataset) -> float:
            if "ImagePositionPatient" in ds:
                return float(ds.ImagePositionPatient[2])
            return 0.0

        series.sort(key=get_slice_pos)

        # pixel_array を積み上げて volume を作成
        vol_list: List[np.ndarray] = []
        for ds in series:
            arr = ds.pixel_array.astype(np.float32)
            vol_list.append(arr)

        volume = np.stack(vol_list, axis=0)  # (num_slices, H, W)
        self.volume = volume
        self.num_slices, self.height, self.width = volume.shape

        # Window 幅とレベルの初期値
        ds0 = series[0]
        try:
            self.window_width = float(ds0.WindowWidth)
            self.window_level = float(ds0.WindowLevel)
        except Exception:
            vmin = float(volume.min())
            vmax = float(volume.max())
            self.window_width = max(vmax - vmin, 1.0)
            self.window_level = 0.5 * (vmin + vmax)

        # スライダ初期値を反映
        self.ww_slider.setValue(int(self.window_width))
        self.wl_slider.setValue(int(self.window_level))
        self.axial_index = 0
        self.reformat_index = self.width // 2
        self.orientation = self.orientation_combo.currentText()

    # -----------------------------
    # スライダ設定
    # -----------------------------
    def setup_sliders(self) -> None:
        """volume 読み込み後にスライダの範囲を設定する"""

        if self.volume is None:
            return

        # Axial
        self.axial_slider.setMinimum(0)
        self.axial_slider.setMaximum(self.num_slices - 1)
        self.axial_slider.setValue(self.axial_index)

        # 再構成
        if self.orientation == "Sagittal":
            max_index = self.width - 1
        else:
            max_index = self.height - 1

        self.reformat_slider.setMinimum(0)
        self.reformat_slider.setMaximum(max_index)
        self.reformat_slider.setValue(self.reformat_index)

        # Window スライダ範囲を画像値に合わせて緩めに調整してもよい
        if self.volume is not None:
            vmin = int(self.volume.min())
            vmax = int(self.volume.max())
            ww_max = max(vmax - vmin, 1)
            self.ww_slider.setMinimum(1)
            self.ww_slider.setMaximum(ww_max * 2)
            self.wl_slider.setMinimum(vmin)
            self.wl_slider.setMaximum(vmax)

    # -----------------------------
    # スライダ・コンボボックスのコールバック
    # -----------------------------
    def on_axial_changed(self, value: int) -> None:
        """Axial スライス番号が変更されたときの処理"""
        self.axial_index = int(value)
        self.update_images()

    def on_reformat_changed(self, value: int) -> None:
        """再構成位置が変更されたときの処理"""
        self.reformat_index = int(value)
        self.update_images()

    def on_window_changed(self, value: int) -> None:
        """Window Width / Level のいずれかが変更されたときの処理"""
        # 両方のスライダ値を読み取る
        self.window_width = float(self.ww_slider.value())
        self.window_level = float(self.wl_slider.value())
        self.update_images()

    def on_orientation_changed(self, text: str) -> None:
        """Sagittal / Coronal の切り替えが行われたときの処理"""
        self.orientation = text
        # orientation に応じて再構成スライダ範囲を更新
        self.setup_sliders()
        self.update_images()

    def on_stretch_toggled(self, checked: bool) -> None:
        """再構成画像を正方形に伸張するかどうかを更新"""
        self.stretch_reformat = bool(checked)
        self.update_images()

    # -----------------------------
    # Window 処理
    # -----------------------------
    def apply_window(self, img: np.ndarray) -> np.ndarray:
        """Window 幅とレベルを適用して 0-255 の uint8 画像に変換する"""

        ww = max(self.window_width, 1.0)
        wl = self.window_level
        low = wl - ww / 2.0
        high = wl + ww / 2.0

        clipped = np.clip(img, low, high)
        norm = (clipped - low) / (high - low)
        norm = np.clip(norm, 0.0, 1.0)
        img_uint8 = (norm * 255.0).astype(np.uint8)
        return img_uint8

    # -----------------------------
    # スライス取得
    # -----------------------------
    def get_axial_slice(self) -> np.ndarray:
        """現在の Axial スライスを Window 適用後の画像として取得する"""

        if self.volume is None:
            return np.zeros((10, 10), dtype=np.uint8)
        index = int(np.clip(self.axial_index, 0, self.num_slices - 1))
        img = self.volume[index, :, :]
        return self.apply_window(img)

    def get_reformat_slice(self) -> np.ndarray:
        """現在の orientation に応じた Sagittal または Coronal スライスを取得する"""

        if self.volume is None:
            return np.zeros((10, 10), dtype=np.uint8)

        if self.orientation == "Sagittal":
            index = int(np.clip(self.reformat_index, 0, self.width - 1))
            img = self.volume[:, :, index]  # (num_slices, height)
        else:
            index = int(np.clip(self.reformat_index, 0, self.height - 1))
            img = self.volume[:, index, :]  # (num_slices, width)

        return self._format_reformat_image(img)

    def _format_reformat_image(self, img: np.ndarray) -> np.ndarray:
        """Window の適用後、必要に応じて再構成画像を正方形へ引き伸ばす"""
        img = self.apply_window(img)
        if not self.stretch_reformat:
            return img
        if img.shape[0] == img.shape[1]:
            return img
        target = max(img.shape)
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize((target, target), Image.BILINEAR)
        return np.array(pil_img, dtype=np.uint8)

    # -----------------------------
    # 描画更新
    # -----------------------------
    def update_images(self) -> None:
        """Axial と再構成画像を描画し, Axial 上に線を表示する"""

        if self.figure is None or self.canvas is None:
            return

        axial_img = self.get_axial_slice()
        reform_img = self.get_reformat_slice()

        def update_imshow(current_im, axis, data):
            if current_im is None or current_im.get_array().shape != data.shape:
                if current_im is not None:
                    current_im.remove()
                return axis.imshow(data, cmap="gray", vmin=0, vmax=255)
            current_im.set_data(data)
            return current_im

        # 画像の更新
        self.axial_im = update_imshow(self.axial_im, self.ax_axial, axial_img)
        self.reformat_im = update_imshow(self.reformat_im, self.ax_reformat, reform_img)

        # 既存の線を削除
        if self.slice_line is not None:
            self.slice_line.remove()
            self.slice_line = None

        # Axial 上に再構成位置を示す線を描画
        if self.volume is not None:
            if self.orientation == "Sagittal":
                # 縦線
                x = int(np.clip(self.reformat_index, 0, self.width - 1))
                self.slice_line = self.ax_axial.axvline(x=x, color="red", linewidth=1)
            else:
                # 横線
                y = int(np.clip(self.reformat_index, 0, self.height - 1))
                self.slice_line = self.ax_axial.axhline(y=y, color="red", linewidth=1)

        # 軸の表示範囲調整
        self.ax_axial.set_xlim(0, axial_img.shape[1])
        self.ax_axial.set_ylim(axial_img.shape[0], 0)
        self.ax_reformat.set_xlim(0, reform_img.shape[1])
        self.ax_reformat.set_ylim(reform_img.shape[0], 0)

        # 再描画
        self.canvas.draw_idle()


def main() -> None:
    """アプリケーションのエントリポイント"""
    app = QApplication([])
    viewer = DicomViewerQt()
    viewer.resize(1000, 600)
    viewer.show()
    app.exec()


if __name__ == "__main__":
    main()
