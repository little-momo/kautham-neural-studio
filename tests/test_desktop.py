"""Optional desktop checks. Run only in an explicitly enabled Qt environment."""

import os
import unittest


@unittest.skipUnless(os.getenv("STUDIO_QT_TESTS") == "1", "Qt checks are opt-in")
class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from kautham_studio.settings import Settings
        from kautham_studio.ui.main_window import Studio

        self.window = Studio(Settings())
        self.addCleanup(self.window.close)

    def test_startup(self):
        from kautham_studio.settings import Settings

        self.assertEqual(self.window.settings(), Settings())
        self.assertTrue(self.window.canvas.renderer.isValid())
        self.assertFalse(self.window.export.isEnabled())
        self.assertIsNone(self.window.job)

    def test_3d_preview(self):
        self.window.fields["dimension"].setValue(3)
        self.window.preview()
        self.assertEqual(self.window.scene.world.dimension, 3)
        self.assertEqual(len(self.window.scene.cloud), 2000)

    def test_query_change_invalidates_result(self):
        from kautham_studio.planning import plan

        w = self.window
        w.complete("plan", plan(w.scene.world, *w.points()))
        self.assertTrue(w.export.isEnabled())
        w.start.setText("0.1, 0.2")
        self.assertFalse(w.export.isEnabled())
        self.assertFalse(w.route)
