"""Floating status popup (top-centre of the screen). All methods must run on the main thread."""

from AppKit import (
    NSBackingStoreBuffered,
    NSColor,
    NSFont,
    NSMakeRect,
    NSPanel,
    NSScreen,
    NSStatusWindowLevel,
    NSTextField,
    NSWindowCollectionBehaviorCanJoinAllSpaces,
    NSWindowCollectionBehaviorFullScreenAuxiliary,
    NSWindowStyleMaskBorderless,
    NSWindowStyleMaskNonactivatingPanel,
)
import objc
import warnings
from PyObjCTools import AppHelper

# Passing NSColor.CGColor() to a layer is fine; PyObjC just warns about the raw pointer.
warnings.filterwarnings("ignore", category=objc.ObjCPointerWarning)

WIDTH, HEIGHT = 420, 76


def _label(frame, size, bold=False, alpha=1.0):
    field = NSTextField.alloc().initWithFrame_(frame)
    field.setBezeled_(False)
    field.setDrawsBackground_(False)
    field.setEditable_(False)
    field.setSelectable_(False)
    field.setTextColor_(NSColor.whiteColor().colorWithAlphaComponent_(alpha))
    field.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
    field.cell().setLineBreakMode_(4)  # truncate tail
    return field


class Popup:
    def __init__(self):
        screen = NSScreen.mainScreen().visibleFrame()
        x = screen.origin.x + (screen.size.width - WIDTH) / 2
        y = screen.origin.y + screen.size.height - HEIGHT - 12
        self.panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(x, y, WIDTH, HEIGHT),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        self.panel.setLevel_(NSStatusWindowLevel)
        self.panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        self.panel.setOpaque_(False)
        self.panel.setBackgroundColor_(NSColor.clearColor())
        self.panel.setIgnoresMouseEvents_(True)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setHasShadow_(True)

        content = self.panel.contentView()
        content.setWantsLayer_(True)
        content.layer().setCornerRadius_(16)
        content.layer().setBackgroundColor_(
            NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.92).CGColor()
        )
        self.title = _label(NSMakeRect(18, 38, WIDTH - 36, 24), 16, bold=True)
        self.detail = _label(NSMakeRect(18, 14, WIDTH - 36, 20), 13, alpha=0.75)
        content.addSubview_(self.title)
        content.addSubview_(self.detail)
        self._generation = 0

    def show(self, title: str, detail: str = "", hide_after: float | None = None):
        self._generation += 1
        self.title.setStringValue_(title)
        self.detail.setStringValue_(detail)
        self.panel.orderFrontRegardless()
        if hide_after:
            gen = self._generation
            # Only hide if nothing newer has been shown since.
            AppHelper.callLater(hide_after, lambda: gen == self._generation and self.panel.orderOut_(None))

    def hide(self):
        self.panel.orderOut_(None)
