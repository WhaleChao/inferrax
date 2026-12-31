// Creates windows and controls, forwards events and reads screen geometry.
// Layout, drawing, state and decisions are in Rust (src/gui.rs, src/window.rs, src/notch.rs).

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

typedef struct {
    const char *identifier;
    const char *parent;
    const char *label;
    const char *value;
    const char *placeholder;
    const char *symbol;
    const char *tip;
    const char *options;
    int64_t selected;
    CGRect frame;
    int32_t kind;
    int32_t style;
    bool enabled;
} IrxControl;

typedef struct {
    void (*ready)(void);
    void (*tick)(void);
    void (*event)(const char *identifier, const char *text, int64_t number);
    // `pointer` is where the pointer is, from the left, or negative.
    // `strong` asks for more contrast.
    void (*draw)(const char *identifier, CGContextRef context, double width, double height, bool dark, bool strong, double pointer);
    bool (*resized)(double width, double height);
    void (*screens)(void);
    void (*hover)(bool inside);
    void (*click)(void);
    void (*picked)(int32_t purpose, const char *path);
    void (*quit)(void);
} IrxCallbacks;

typedef struct {
    CGRect frame;
    CGRect visible;
    CGRect left;
    CGRect right;
    double safeTop;
} IrxScreen;

// The same numbers as in src/window.rs.
enum {
    KindLabel, KindText, KindPopup, KindSwitch, KindButton, KindList, KindLog, KindCanvas, KindTabs,
    KindDrop, KindScroll, KindGroup, KindLine, KindMenu, KindFloat
};
enum {
    StyleBody, StyleSecondary, StyleCaption, StyleHeading, StyleTitle, StyleMono, StyleMonoWrapped,
    StyleEmptyTitle, StyleEmptyText, StyleGood, StyleBusy, StyleBad, StyleQuiet, StylePrimary, StyleIcon,
    StyleLink, StylePlain, StyleHeadline
};
enum { WindowMain, WindowPanel, WindowMenu, WindowDialog, WindowPreferences };

static const NSTimeInterval HoverDelay = 0.12;
static const NSTimeInterval LeaveDelay = 0.2;
static const double SidebarSmallest = 200, SidebarUsual = 252, SidebarLargest = 340;

static IrxCallbacks callbacks;

static NSString *string(const char *text) {
    return (text ? [NSString stringWithUTF8String:text] : nil) ?: @"";
}

static BOOL isDark(NSAppearance *appearance) {
    NSAppearanceName name = [appearance bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]];
    return [name isEqualToString:NSAppearanceNameDarkAqua];
}

// Whether the user turned on Increase Contrast.
static BOOL isStrong(void) { return NSWorkspace.sharedWorkspace.accessibilityDisplayShouldIncreaseContrast; }

static void redraw(NSView *view) {
    view.needsDisplay = YES;
    for (NSView *child in view.subviews) redraw(child);
}

// The last two are for Increase Contrast.
static NSColor *contrasting(NSColor *light, NSColor *dark, NSColor *strongLight, NSColor *strongDark) {
    return [NSColor colorWithName:nil dynamicProvider:^(NSAppearance *appearance) {
        BOOL strong = isStrong();
        if (isDark(appearance)) return strong ? strongDark : dark;
        return strong ? strongLight : light;
    }];
}

static NSColor *adaptive(NSColor *light, NSColor *dark) { return contrasting(light, dark, light, dark); }

static NSColor *rgb(double r, double g, double b) { return [NSColor colorWithSRGBRed:r green:g blue:b alpha:1]; }

static NSColor *pageColor(void) { return adaptive(NSColor.whiteColor, rgb(0.106, 0.114, 0.122)); }
static NSColor *buttonColor(void) { return adaptive(rgb(0.863, 0.886, 0.902), rgb(0.227, 0.247, 0.263)); }
// The cyan of the logo, dark enough to read in light mode.
static NSColor *accentColor(void) {
    return contrasting(rgb(0.0, 0.455, 0.537), rgb(0.122, 0.839, 0.949), rgb(0.0, 0.35, 0.42), rgb(0.122, 0.839, 0.949));
}
static NSColor *onAccentColor(void) { return adaptive(NSColor.whiteColor, rgb(0.024, 0.149, 0.173)); }
// The same for the system's own buttons. macOS lightens it, so white text needs a deeper one.
static NSColor *tintColor(void) { return adaptive(rgb(0.0, 0.392, 0.467), rgb(0.122, 0.839, 0.949)); }
static NSColor *washColor(void) {
    return adaptive([NSColor colorWithSRGBRed:0.0 green:0.455 blue:0.537 alpha:0.12],
                    [NSColor colorWithSRGBRed:0.122 green:0.839 blue:0.949 alpha:0.16]);
}
static NSColor *selectionColor(void) {
    return contrasting([NSColor colorWithWhite:0 alpha:0.09], [NSColor colorWithWhite:1 alpha:0.12],
                       [NSColor colorWithWhite:0 alpha:0.18], [NSColor colorWithWhite:1 alpha:0.24]);
}
// Darker than the system's own in light mode, where that is too faint for small text.
static NSColor *secondaryColor(void) {
    return contrasting(rgb(0.349, 0.384, 0.416), rgb(0.647, 0.671, 0.694), rgb(0.2, 0.227, 0.251), rgb(0.851, 0.867, 0.882));
}
static NSColor *boxColor(void) {
    return adaptive([NSColor colorWithWhite:0 alpha:0.035], [NSColor colorWithWhite:1 alpha:0.045]);
}

// Status colours that stay readable as text on the page.
static NSColor *statusColor(int32_t style) {
    switch (style) {
    case StyleGood: return contrasting(rgb(0.05, 0.50, 0.24), rgb(0.25, 0.83, 0.45), rgb(0.02, 0.36, 0.16), rgb(0.45, 0.93, 0.6));
    case StyleBusy: return contrasting(rgb(0.62, 0.38, 0.0), rgb(1.0, 0.74, 0.28), rgb(0.43, 0.26, 0.0), rgb(1.0, 0.83, 0.5));
    case StyleBad: return contrasting(rgb(0.76, 0.13, 0.12), rgb(1.0, 0.47, 0.44), rgb(0.58, 0.06, 0.06), rgb(1.0, 0.68, 0.66));
    default: return secondaryColor();
    }
}

@interface IRXFlippedView : NSView
@end
@implementation IRXFlippedView
- (BOOL)isFlipped { return YES; }
@end

@interface IRXPanelView : IRXFlippedView
@end
@implementation IRXPanelView
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *area in self.trackingAreas) [self removeTrackingArea:area];
    NSTrackingAreaOptions options = NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways | NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect options:options owner:self userInfo:nil]];
}
// A pointer that only passes by on its way to the menu bar should not open the panel.
- (void)open { callbacks.hover(true); }
- (void)close { callbacks.hover(false); }
- (void)mouseEntered:(NSEvent *)event {
    (void)event;
    [NSObject cancelPreviousPerformRequestsWithTarget:self];
    [self performSelector:@selector(open) withObject:nil afterDelay:HoverDelay];
}
- (void)mouseExited:(NSEvent *)event {
    (void)event;
    [NSObject cancelPreviousPerformRequestsWithTarget:self];
    [self performSelector:@selector(close) withObject:nil afterDelay:LeaveDelay];
}
- (void)mouseDown:(NSEvent *)event { (void)event; callbacks.click(); }
@end

@interface IRXCanvas : NSView
// Whether the pointer or the arrow keys read values from it.
@property (nonatomic) BOOL readable;
@property (nonatomic) double pointer;
@end
@implementation IRXCanvas
- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    _pointer = -1;
    return self;
}
- (void)setReadable:(BOOL)readable {
    if (_readable == readable) return;
    _readable = readable;
    [self updateTrackingAreas];
}
- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *area in self.trackingAreas) [self removeTrackingArea:area];
    if (!self.readable) return;
    NSTrackingAreaOptions options = NSTrackingMouseEnteredAndExited | NSTrackingMouseMoved | NSTrackingActiveInKeyWindow |
                                    NSTrackingInVisibleRect;
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect options:options owner:self userInfo:nil]];
}
- (void)read:(double)x {
    self.pointer = x;
    self.needsDisplay = YES;
}
- (void)mouseMoved:(NSEvent *)event { [self read:[self convertPoint:event.locationInWindow fromView:nil].x]; }
- (void)mouseExited:(NSEvent *)event { (void)event; [self read:-1]; }
// Only the keyboard leads here. A click has nothing to do, so it should not draw a focus ring.
- (BOOL)acceptsFirstResponder { return self.readable && NSApp.currentEvent.type != NSEventTypeLeftMouseDown; }
- (BOOL)resignFirstResponder {
    [self read:-1];
    return [super resignFirstResponder];
}
- (NSRect)focusRingMaskBounds { return self.bounds; }
- (void)drawFocusRingMask { NSRectFill(self.bounds); }
- (void)keyDown:(NSEvent *)event {
    // The labels of the scale are at the right.
    static const double Step = 8, Scale = 44;
    NSString *keys = event.charactersIgnoringModifiers;
    unichar key = keys.length > 0 ? [keys characterAtIndex:0] : 0;
    if (key != NSLeftArrowFunctionKey && key != NSRightArrowFunctionKey) {
        [super keyDown:event];
        return;
    }
    double end = self.bounds.size.width - Scale, from = self.pointer < 0 ? end : self.pointer;
    [self read:MAX(0, MIN(end, from + (key == NSLeftArrowFunctionKey ? -Step : Step)))];
}
- (BOOL)acceptsFirstMouse:(NSEvent *)event { (void)event; return YES; }
- (void)viewDidChangeEffectiveAppearance { self.needsDisplay = YES; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    CGContextRef context = NSGraphicsContext.currentContext.CGContext;
    if (!context) return;
    callbacks.draw(self.identifier.UTF8String, context, self.bounds.size.width, self.bounds.size.height,
                   isDark(self.effectiveAppearance), isStrong(), self.pointer);
}
@end

// A rounded background, tinted with a status colour if it has one, or a hairline.
@interface IRXBox : NSView
@property int32_t style;
@property int32_t kind;
@end
@implementation IRXBox
- (void)viewDidChangeEffectiveAppearance { self.needsDisplay = YES; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    if (self.kind == KindLine) {
        [NSColor.separatorColor setFill];
        NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);
        return;
    }
    BOOL tinted = self.style == StyleGood || self.style == StyleBusy || self.style == StyleBad;
    NSColor *fill = self.style == StylePrimary ? washColor() : boxColor();
    [(tinted ? [statusColor(self.style) colorWithAlphaComponent:0.12] : fill) setFill];
    [[NSBezierPath bezierPathWithRoundedRect:self.bounds xRadius:12 yRadius:12] fill];
    if (!isStrong()) return;
    [(tinted ? statusColor(self.style) : secondaryColor()) setStroke];
    [[NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 0.5, 0.5) xRadius:12 yRadius:12] stroke];
}
@end

// Works with the first click, also while another app is in front.
@interface IRXButton : NSButton
@end
@implementation IRXButton
- (BOOL)acceptsFirstMouse:(NSEvent *)event { (void)event; return YES; }
@end

// A filled button that draws itself. The black panel is never active, so the system would leave out
// the colour there. Before macOS 26 the system does not adapt the text to the colour.
@interface IRXPaintedButton : IRXButton
@property int32_t look;
@end
@implementation IRXPaintedButton
- (NSBezierPath *)shape {
    double radius = self.bounds.size.height / 2;
    return [NSBezierPath bezierPathWithRoundedRect:self.bounds xRadius:radius yRadius:radius];
}
- (NSRect)focusRingMaskBounds { return self.bounds; }
- (void)drawFocusRingMask { [[self shape] fill]; }
- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    self.needsDisplay = YES;
}
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    // Its dark text would be unreadable on a faded colour, so it only has that while it works.
    BOOL primary = self.look == StylePrimary && self.enabled;
    CGContextRef context = NSGraphicsContext.currentContext.CGContext;
    CGContextSaveGState(context);
    CGContextSetAlpha(context, self.enabled ? 1 : 0.55);
    [(primary ? accentColor() : buttonColor()) setFill];
    [[self shape] fill];
    if (self.highlighted) {
        [[NSColor colorWithWhite:0 alpha:0.18] setFill];
        [[self shape] fill];
    }
    NSDictionary *look = @{
        NSFontAttributeName: [NSFont systemFontOfSize:self.bounds.size.height >= 36 ? 15 : 13
                                               weight:primary ? NSFontWeightSemibold : NSFontWeightMedium],
        NSForegroundColorAttributeName: primary ? onAccentColor() : NSColor.labelColor,
    };
    NSSize size = [self.title sizeWithAttributes:look];
    NSRect bounds = self.bounds;
    [self.title drawAtPoint:NSMakePoint((bounds.size.width - size.width) / 2, (bounds.size.height - size.height) / 2)
             withAttributes:look];
    CGContextRestoreGState(context);
}
@end

// The one file or folder that is dragged, or nil.
static NSString *droppedPath(id<NSDraggingInfo> info) {
    NSArray<NSURL *> *urls = [info.draggingPasteboard readObjectsForClasses:@[NSURL.class]
                                                                   options:@{NSPasteboardURLReadingFileURLsOnlyKey: @YES}];
    return urls.count == 1 ? urls[0].path : nil;
}

// Covers the page while a model is dragged over the window.
@interface IRXDropCover : NSView
@end
@implementation IRXDropCover
- (NSView *)hitTest:(NSPoint)point { (void)point; return nil; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    [[pageColor() colorWithAlphaComponent:0.92] setFill];
    NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);
    NSBezierPath *path = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 14, 14) xRadius:12 yRadius:12];
    [washColor() setFill];
    [path fill];
    CGFloat dashes[] = {6, 5};
    [path setLineDash:dashes count:2 phase:0];
    path.lineWidth = 2;
    [accentColor() setStroke];
    [path stroke];
    NSString *text = @"Drop to add this model";
    NSDictionary *look = @{NSFontAttributeName: [NSFont systemFontOfSize:17 weight:NSFontWeightSemibold],
                           NSForegroundColorAttributeName: NSColor.labelColor};
    NSSize size = [text sizeWithAttributes:look];
    [text drawAtPoint:NSMakePoint((self.bounds.size.width - size.width) / 2, (self.bounds.size.height - size.height) / 2)
        withAttributes:look];
}
@end

// A dashed area that takes one file or folder.
@interface IRXDrop : NSView
@property (copy) NSString *text;
@property BOOL inside;
@end
@implementation IRXDrop
- (instancetype)init {
    self = [super initWithFrame:NSZeroRect];
    [self registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
    return self;
}
- (void)viewDidChangeEffectiveAppearance { self.needsDisplay = YES; }
- (void)mark:(BOOL)inside {
    self.inside = inside;
    self.needsDisplay = YES;
}
- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)info {
    BOOL fits = droppedPath(info) != nil;
    [self mark:fits];
    return fits ? NSDragOperationCopy : NSDragOperationNone;
}
- (void)draggingExited:(id<NSDraggingInfo>)info { (void)info; [self mark:NO]; }
- (BOOL)performDragOperation:(id<NSDraggingInfo>)info {
    NSString *path = droppedPath(info);
    [self mark:NO];
    if (!path) return NO;
    callbacks.event(self.identifier.UTF8String, path.UTF8String, 0);
    return YES;
}
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    NSBezierPath *path = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 1, 1) xRadius:12 yRadius:12];
    if (self.inside) {
        [washColor() setFill];
        [path fill];
    }
    CGFloat dashes[] = {5, 4};
    [path setLineDash:dashes count:2 phase:0];
    path.lineWidth = 1.5;
    [(self.inside ? accentColor() : NSColor.separatorColor) setStroke];
    [path stroke];
    NSDictionary *look = @{NSFontAttributeName: [NSFont systemFontOfSize:13], NSForegroundColorAttributeName: secondaryColor()};
    NSSize size = [self.text sizeWithAttributes:look];
    [self.text drawAtPoint:NSMakePoint((self.bounds.size.width - size.width) / 2, self.bounds.size.height - 34) withAttributes:look];
}
@end

// A bar of system glass that floats above the page.
@interface IRXFloat : IRXFlippedView
@property IRXFlippedView *content;
@property NSView *plate;
@end
@implementation IRXFloat
- (instancetype)init {
    self = [super initWithFrame:NSZeroRect];
    self.content = [IRXFlippedView new];
    if (@available(macOS 26.0, *)) {
        NSGlassEffectView *glass = [NSGlassEffectView new];
        glass.contentView = self.content;
        self.plate = glass;
    } else {
        NSVisualEffectView *material = [NSVisualEffectView new];
        material.material = NSVisualEffectMaterialPopover;
        material.blendingMode = NSVisualEffectBlendingModeWithinWindow;
        material.state = NSVisualEffectStateActive;
        material.wantsLayer = YES;
        material.layer.masksToBounds = YES;
        [material addSubview:self.content];
        self.plate = material;
    }
    [self addSubview:self.plate];
    return self;
}
- (void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    self.needsLayout = YES;
}
- (void)layout {
    [super layout];
    double radius = self.bounds.size.height / 2;
    self.plate.frame = self.bounds;
    self.content.frame = self.plate.bounds;
    if (@available(macOS 26.0, *)) ((NSGlassEffectView *)self.plate).cornerRadius = radius;
    else self.plate.layer.cornerRadius = radius;
}
@end

// The window with the settings of the app. Escape closes it.
@interface IRXPreferences : NSWindow
@end
@implementation IRXPreferences
- (void)cancelOperation:(id)sender { [self performClose:sender]; }
@end

@interface IRXDialog : NSWindow
@end
@implementation IRXDialog
- (void)cancelOperation:(id)sender { (void)sender; callbacks.event("close_sheet", "", 0); }
@end

@interface IRXPanel : NSPanel
@end
@implementation IRXPanel
- (BOOL)canBecomeKeyWindow { return NO; }
- (BOOL)canBecomeMainWindow { return NO; }
- (NSRect)constrainFrameRect:(NSRect)frame toScreen:(NSScreen *)screen { (void)screen; return frame; }
@end

// A quiet selection. The one coloured button on the page is the next thing to do.
@interface IRXRow : NSTableRowView
@end
@implementation IRXRow
- (void)setEmphasized:(BOOL)emphasized {
    [super setEmphasized:emphasized];
    self.needsDisplay = YES;
}
- (void)drawSelectionInRect:(NSRect)dirty {
    (void)dirty;
    [selectionColor() setFill];
    [[NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 10, 1) xRadius:8 yRadius:8] fill];
    // The keys go to the list.
    if (!self.emphasized) return;
    NSBezierPath *ring = [NSBezierPath bezierPathWithRoundedRect:NSInsetRect(self.bounds, 10.75, 1.75) xRadius:7.25 yRadius:7.25];
    ring.lineWidth = 1.5;
    [accentColor() setStroke];
    [ring stroke];
}
- (NSBackgroundStyle)interiorBackgroundStyle { return NSBackgroundStyleNormal; }
@end

// An item of the list that only names the group below it.
static BOOL isHeader(NSString *item) { return [item hasPrefix:@"\x1d"]; }

@interface IRXHeaderCell : NSTableCellView
@end
@implementation IRXHeaderCell
- (instancetype)init {
    self = [super initWithFrame:NSZeroRect];
    NSTextField *name = [NSTextField labelWithString:@""];
    name.font = [NSFont systemFontOfSize:11 weight:NSFontWeightSemibold];
    name.textColor = secondaryColor();
    [self addSubview:name];
    self.textField = name;
    return self;
}
- (BOOL)isFlipped { return YES; }
- (void)layout {
    [super layout];
    self.textField.frame = NSMakeRect(2, 11, self.bounds.size.width - 4, 15);
}
@end

// The Delete key asks to remove a model, Return opens it, and a right click offers what fits it.
@interface IRXTable : NSTableView
// The menu of the selected model, made by `Page::list_menu` in src/window.rs.
@property (copy) NSArray<NSString *> *commands;
@end
@implementation IRXTable
- (void)keyDown:(NSEvent *)event {
    NSString *keys = event.charactersIgnoringModifiers;
    unichar key = keys.length > 0 ? [keys characterAtIndex:0] : 0;
    if (key == NSDeleteCharacter || key == NSBackspaceCharacter || key == NSDeleteFunctionKey) {
        callbacks.event("ask_remove", "", 0);
    } else if (key == NSCarriageReturnCharacter || key == NSEnterCharacter) {
        callbacks.event("models.open", "", 0);
    } else {
        [super keyDown:event];
    }
}
- (NSMenu *)menuForEvent:(NSEvent *)event {
    NSInteger row = [self rowAtPoint:[self convertPoint:event.locationInWindow fromView:nil]];
    if (row < 0 || ![self.delegate tableView:self shouldSelectRow:row]) return nil;
    // Rust answers a new selection at once, so the commands are about this row.
    [self selectRowIndexes:[NSIndexSet indexSetWithIndex:(NSUInteger)row] byExtendingSelection:NO];
    NSMenu *menu = [NSMenu new];
    menu.autoenablesItems = NO;
    for (NSString *command in self.commands) {
        NSArray<NSString *> *parts = [command componentsSeparatedByString:@"\x1e"];
        if (parts.count < 3) {
            [menu addItem:NSMenuItem.separatorItem];
            continue;
        }
        NSMenuItem *item = [menu addItemWithTitle:parts[1] action:@selector(choose:) keyEquivalent:@""];
        item.target = self;
        item.identifier = parts[0];
        item.enabled = [parts[2] isEqualToString:@"1"];
    }
    return menu;
}
- (void)choose:(NSMenuItem *)sender { callbacks.event(sender.identifier.UTF8String, "", 0); }
@end

// Name, note and status dot of one model.
@interface IRXModelCell : NSTableCellView
@property NSTextField *note;
@property NSTextField *dot;
@end
@implementation IRXModelCell
- (instancetype)init {
    self = [super initWithFrame:NSZeroRect];
    NSTextField *name = [NSTextField labelWithString:@""];
    name.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
    self.note = [NSTextField labelWithString:@""];
    self.note.font = [NSFont systemFontOfSize:11];
    self.note.textColor = secondaryColor();
    self.dot = [NSTextField labelWithString:@"●"];
    self.dot.font = [NSFont systemFontOfSize:9];
    self.dot.accessibilityElement = NO;
    for (NSTextField *label in @[name, self.note]) label.lineBreakMode = NSLineBreakByTruncatingMiddle;
    for (NSTextField *label in @[name, self.note, self.dot]) [self addSubview:label];
    self.textField = name;
    return self;
}
- (BOOL)isFlipped { return YES; }
- (void)layout {
    [super layout];
    double width = self.bounds.size.width;
    self.textField.frame = NSMakeRect(2, 5, width - 4, 17);
    double indent = self.dot.hidden ? 0 : 13;
    self.dot.frame = NSMakeRect(1, 24, 14, 13);
    self.note.frame = NSMakeRect(2 + indent, 23, width - 4 - indent, 15);
}
- (void)show:(NSString *)item {
    NSArray<NSString *> *parts = [item componentsSeparatedByString:@"\x1e"];
    self.textField.stringValue = parts[0];
    self.note.stringValue = parts.count > 1 ? parts[1] : @"";
    BOOL dot = parts.count > 2 && parts[2].length > 0;
    self.dot.hidden = !dot;
    if (dot) self.dot.textColor = statusColor(parts[2].intValue);
    self.toolTip = parts[0];
    self.needsLayout = YES;
}
@end

// The right side of the window. It reaches below the toolbar, and the page in it does not.
@interface IRXHost : IRXFlippedView
@end

// The list of models with the button below it. AppKit decides its size and draws its background.
@interface IRXSidebar : IRXFlippedView
@end

@interface IRXController : NSObject <NSApplicationDelegate, NSWindowDelegate, NSDraggingDestination, NSToolbarDelegate, NSMenuDelegate, NSTextFieldDelegate, NSTableViewDataSource, NSTableViewDelegate>
@property NSSize size;
@property NSSize minimum;
@property double smallestPage;
@property NSTimeInterval interval;
@property NSWindow *window;
@property NSSplitViewController *split;
@property IRXSidebar *sidebar;
@property IRXFlippedView *page;
@property IRXDropCover *cover;
// The size of the page that Rust knows.
@property NSSize reported;
@property BOOL started;
@property NSMutableDictionary<NSString *, NSToolbarItem *> *toolbarItems;
@property NSMenuItem *sidebarItem;
@property IRXPanel *panel;
@property IRXDialog *dialog;
@property IRXPreferences *preferences;
// Whether Rust wants it open. The window itself says no while the app is hidden.
@property BOOL preferencesShown;
// The text to find in the log, and which of the matches to show.
@property (copy) NSString *term;
@property NSInteger place;
@property NSArray<NSMutableDictionary<NSString *, NSView *> *> *views;
@property NSMutableDictionary<NSString *, NSString *> *shapes;
@property NSMutableDictionary<NSString *, NSArray<NSString *> *> *items;
@property NSMutableDictionary<NSString *, NSMenuItem *> *menuItems;
@property NSMutableDictionary<NSString *, NSMenu *> *menus;
@property BOOL updating;
- (void)placePage;
@end

static IRXController *controller;

@implementation IRXHost
- (void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    self.needsLayout = YES;
}
- (void)layout {
    [super layout];
    [controller placePage];
}
@end

@implementation IRXSidebar
- (void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    self.needsLayout = YES;
}
- (void)layout {
    [super layout];
    static const double Footer = 48;
    NSDictionary<NSString *, NSView *> *views = controller.views[WindowMain];
    NSSize size = self.bounds.size;
    double top = self.safeAreaInsets.top;
    views[@"models"].frame = NSMakeRect(0, top, size.width, MAX(0, size.height - top - Footer));
    views[@"start_adding"].frame = NSMakeRect(16, size.height - Footer + 8, 130, 28);
}
@end

@implementation IRXController

- (NSMenu *)submenu:(NSString *)title in:(NSMenu *)bar {
    NSMenuItem *item = [bar addItemWithTitle:title action:nil keyEquivalent:@""];
    item.submenu = [[NSMenu alloc] initWithTitle:title];
    return item.submenu;
}

- (void)buildMenu {
    NSMenu *bar = [NSMenu new];
    NSMenu *app = [self submenu:@"Inferrax" in:bar];
    [app addItemWithTitle:@"About Inferrax" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [app addItem:NSMenuItem.separatorItem];
    [app addItemWithTitle:@"Settings…" action:@selector(openSettings:) keyEquivalent:@","].target = self;
    [app addItem:NSMenuItem.separatorItem];
    [app addItemWithTitle:@"Hide Inferrax" action:@selector(hide:) keyEquivalent:@"h"];
    [app addItemWithTitle:@"Hide Others" action:@selector(hideOtherApplications:) keyEquivalent:@"h"].keyEquivalentModifierMask =
        NSEventModifierFlagCommand | NSEventModifierFlagOption;
    [app addItemWithTitle:@"Show All" action:@selector(unhideAllApplications:) keyEquivalent:@""];
    [app addItem:NSMenuItem.separatorItem];
    [app addItemWithTitle:@"Quit Inferrax" action:@selector(terminate:) keyEquivalent:@"q"];
    self.menus[@"Model"] = [self submenu:@"Model" in:bar];
    NSMenu *edit = [self submenu:@"Edit" in:bar];
    [edit addItemWithTitle:@"Undo" action:NSSelectorFromString(@"undo:") keyEquivalent:@"z"];
    [edit addItemWithTitle:@"Redo" action:NSSelectorFromString(@"redo:") keyEquivalent:@"Z"];
    [edit addItem:NSMenuItem.separatorItem];
    [edit addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [edit addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [edit addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [edit addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    NSMenu *view = [self submenu:@"View" in:bar];
    self.menus[@"View"] = view;
    self.sidebarItem = [view addItemWithTitle:@"Hide Sidebar" action:@selector(toggleSidebar:) keyEquivalent:@"s"];
    self.sidebarItem.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagControl;
    self.sidebarItem.target = self;
    [view addItem:NSMenuItem.separatorItem];
    view.delegate = self;
    NSMenu *window = [self submenu:@"Window" in:bar];
    [window addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [window addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
    [window addItemWithTitle:@"Show Main Window" action:@selector(showWindow:) keyEquivalent:@"0"].target = self;
    for (NSMenu *menu in self.menus.allValues) menu.autoenablesItems = NO;
    // AppKit still decides whether there is something to copy or to undo.
    [edit addItem:NSMenuItem.separatorItem];
    self.menus[@"Edit"] = edit;
    NSApp.mainMenu = bar;
    NSApp.windowsMenu = window;
}

- (void)toggleSidebar:(id)sender { [self.split toggleSidebar:sender]; }

- (void)menuNeedsUpdate:(NSMenu *)menu {
    (void)menu;
    self.sidebarItem.title = self.split.splitViewItems.firstObject.collapsed ? @"Show Sidebar" : @"Hide Sidebar";
}

- (void)showWindow:(id)sender {
    (void)sender;
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)openSettings:(id)sender {
    callbacks.event("preferences", "", 0);
    [self.preferences makeKeyAndOrderFront:sender];
    [NSApp activateIgnoringOtherApps:YES];
}

// Rust closes the settings itself, so it always knows whether they are open.
- (BOOL)windowShouldClose:(NSWindow *)window {
    if (window != self.preferences) return YES;
    callbacks.event("close_preferences", "", 0);
    return NO;
}

// The Dynamic Island opens inferrax://active.
- (void)application:(NSApplication *)app openURLs:(NSArray<NSURL *> *)urls {
    (void)app;
    (void)urls;
    if (self.views) callbacks.event("open_active", "", 0);
}

- (void)applicationDidBecomeActive:(NSNotification *)notification {
    (void)notification;
    if (self.views) callbacks.event("activated", "", 0);
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
    // One for each window. The menu has none. They have to be there before the window is made:
    // restoring its size already asks for a layout.
    self.views = @[[NSMutableDictionary new], [NSMutableDictionary new], [NSMutableDictionary new], [NSMutableDictionary new],
                   [NSMutableDictionary new]];
    self.term = @"";
    self.shapes = [NSMutableDictionary new];
    self.items = [NSMutableDictionary new];
    self.menuItems = [NSMutableDictionary new];
    self.menus = [NSMutableDictionary new];
    self.toolbarItems = [NSMutableDictionary new];
    [self buildMenu];
    [self buildSplit];

    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable |
                              NSWindowStyleMaskResizable | NSWindowStyleMaskFullSizeContentView;
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, self.size.width, self.size.height)
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    self.window.title = @"Inferrax";
    self.window.backgroundColor = pageColor();
    self.window.releasedWhenClosed = NO;
    self.window.autorecalculatesKeyViewLoop = YES;
    self.window.contentViewController = self.split;
    NSToolbar *toolbar = [[NSToolbar alloc] initWithIdentifier:@"InferraxToolbar"];
    toolbar.delegate = self;
    toolbar.displayMode = NSToolbarDisplayModeIconOnly;
    toolbar.centeredItemIdentifiers = [NSSet setWithObject:@"tab"];
    self.window.toolbar = toolbar;
    self.window.toolbarStyle = NSWindowToolbarStyleUnified;
    self.window.contentMinSize = self.minimum;
    [self.window setContentSize:self.size];
    // A window passes on what is dragged over it to its delegate.
    self.window.delegate = self;
    [self.window registerForDraggedTypes:@[NSPasteboardTypeFileURL]];
    [self.window center];
    self.window.frameAutosaveName = @"InferraxMain";

    self.panel = [[IRXPanel alloc] initWithContentRect:NSMakeRect(0, 0, 10, 10)
                                             styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
                                               backing:NSBackingStoreBuffered
                                                 defer:NO];
    self.panel.releasedWhenClosed = NO;
    self.panel.contentView = [IRXPanelView new];
    self.panel.contentView.wantsLayer = YES;
    // The panel continues the black of the notch in every appearance.
    self.panel.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    self.panel.opaque = NO;
    self.panel.backgroundColor = NSColor.clearColor;
    self.panel.hasShadow = NO;
    self.panel.hidesOnDeactivate = NO;
    self.panel.level = NSStatusWindowLevel;
    self.panel.collectionBehavior = NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorStationary |
                                    NSWindowCollectionBehaviorFullScreenAuxiliary | NSWindowCollectionBehaviorIgnoresCycle;

    self.dialog = [[IRXDialog alloc] initWithContentRect:NSMakeRect(0, 0, 500, 300)
                                               styleMask:NSWindowStyleMaskTitled
                                                 backing:NSBackingStoreBuffered
                                                   defer:NO];
    self.dialog.releasedWhenClosed = NO;
    self.dialog.backgroundColor = pageColor();
    self.dialog.contentView = [IRXFlippedView new];
    self.dialog.autorecalculatesKeyViewLoop = YES;
    self.dialog.preventsApplicationTerminationWhenModal = NO;

    self.preferences = [[IRXPreferences alloc] initWithContentRect:NSMakeRect(0, 0, 500, 180)
                                                         styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
                                                           backing:NSBackingStoreBuffered
                                                             defer:NO];
    self.preferences.title = @"Inferrax Settings";
    self.preferences.releasedWhenClosed = NO;
    self.preferences.backgroundColor = pageColor();
    self.preferences.contentView = [IRXFlippedView new];
    self.preferences.autorecalculatesKeyViewLoop = YES;
    self.preferences.delegate = self;

    // Increase Contrast can change while the app is open.
    [NSWorkspace.sharedWorkspace.notificationCenter addObserverForName:NSWorkspaceAccessibilityDisplayOptionsDidChangeNotification
                                                                object:nil
                                                                 queue:NSOperationQueue.mainQueue
                                                            usingBlock:^(NSNotification *note) {
        (void)note;
        for (NSWindow *window in NSApp.windows) redraw(window.contentView);
    }];
    callbacks.ready();
    self.started = YES;
    [self.window layoutIfNeeded];
    [self placePage];
    [self showWindow:nil];
    [self.window makeFirstResponder:((NSScrollView *)self.views[WindowMain][@"models"]).documentView];
    NSTimer *timer = [NSTimer timerWithTimeInterval:self.interval repeats:YES block:^(NSTimer *t) {
        (void)t;
        [self placePage];
        callbacks.tick();
    }];
    [NSRunLoop.mainRunLoop addTimer:timer forMode:NSRunLoopCommonModes];
}

- (void)applicationWillTerminate:(NSNotification *)notification { (void)notification; callbacks.quit(); }
- (void)applicationDidChangeScreenParameters:(NSNotification *)notification { (void)notification; callbacks.screens(); }
- (BOOL)applicationSupportsSecureRestorableState:(NSApplication *)app { (void)app; return YES; }
- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    (void)app;
    (void)visible;
    [self showWindow:nil];
    return YES;
}

- (void)openRow:(NSTableView *)table {
    NSInteger row = table.clickedRow;
    if (row >= 0 && [self tableView:table shouldSelectRow:row]) callbacks.event("models.open", "", 0);
}

- (NSDragOperation)draggingEntered:(id<NSDraggingInfo>)info {
    // The dialog for a new model has its own place to drop one.
    if (self.window.attachedSheet || !droppedPath(info)) return NSDragOperationNone;
    NSView *host = self.page.superview;
    self.cover = [[IRXDropCover alloc] initWithFrame:host.bounds];
    self.cover.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [host addSubview:self.cover];
    return NSDragOperationCopy;
}
- (NSDragOperation)draggingUpdated:(id<NSDraggingInfo>)info {
    (void)info;
    return self.cover ? NSDragOperationCopy : NSDragOperationNone;
}
- (void)draggingExited:(id<NSDraggingInfo>)info { (void)info; [self uncover]; }
- (void)draggingEnded:(id<NSDraggingInfo>)info { (void)info; [self uncover]; }
- (BOOL)performDragOperation:(id<NSDraggingInfo>)info {
    NSString *path = droppedPath(info);
    [self uncover];
    if (!path) return NO;
    callbacks.event("drop_model", path.UTF8String, 0);
    return YES;
}
- (void)uncover {
    [self.cover removeFromSuperview];
    self.cover = nil;
}

- (void)buildSplit {
    self.sidebar = [[IRXSidebar alloc] initWithFrame:NSMakeRect(0, 0, SidebarUsual, self.size.height)];
    IRXHost *host = [[IRXHost alloc] initWithFrame:NSMakeRect(0, 0, self.size.width - SidebarUsual, self.size.height)];
    self.page = [IRXFlippedView new];
    self.page.wantsLayer = YES;
    [host addSubview:self.page];
    NSViewController *left = [NSViewController new], *right = [NSViewController new];
    left.view = self.sidebar;
    right.view = host;
    NSSplitViewItem *side = [NSSplitViewItem sidebarWithViewController:left];
    side.minimumThickness = SidebarSmallest;
    side.maximumThickness = SidebarLargest;
    NSSplitViewItem *main = [NSSplitViewItem splitViewItemWithViewController:right];
    main.minimumThickness = self.smallestPage;
    main.titlebarSeparatorStyle = NSTitlebarSeparatorStyleNone;
    self.split = [NSSplitViewController new];
    [self.split addSplitViewItem:side];
    [self.split addSplitViewItem:main];
    self.split.splitView.autosaveName = @"InferraxSidebar";
}

// Keep the page below the toolbar and tell Rust how large it is. Rust cannot take the size while it
// changes controls, so the timer calls this as well.
- (void)placePage {
    NSView *host = self.page.superview;
    NSRect room = host.bounds;
    double top = host.safeAreaInsets.top;
    room.origin.y += top;
    room.size.height -= top;
    if (!NSEqualRects(self.page.frame, room)) self.page.frame = room;
    if (!self.started || NSEqualSizes(self.reported, room.size)) return;
    if (callbacks.resized(room.size.width, room.size.height)) self.reported = room.size;
}

- (NSArray<NSToolbarItemIdentifier> *)toolbarDefaultItemIdentifiers:(NSToolbar *)toolbar {
    (void)toolbar;
    return @[NSToolbarToggleSidebarItemIdentifier, NSToolbarSidebarTrackingSeparatorItemIdentifier, NSToolbarFlexibleSpaceItemIdentifier];
}

- (NSArray<NSToolbarItemIdentifier> *)toolbarAllowedItemIdentifiers:(NSToolbar *)toolbar {
    return [[self toolbarDefaultItemIdentifiers:toolbar] arrayByAddingObjectsFromArray:@[@"tab", @"load", @"unload"]];
}

- (NSToolbarItem *)toolbar:(NSToolbar *)toolbar itemForItemIdentifier:(NSToolbarItemIdentifier)identifier willBeInsertedIntoToolbar:(BOOL)inserted {
    (void)toolbar;
    (void)inserted;
    return self.toolbarItems[identifier];
}

- (void)activateItem:(NSToolbarItem *)sender { callbacks.event(sender.itemIdentifier.UTF8String, "", 0); }

// The name and the state of the model are the title of the window. The rest are items.
- (void)putToolbarItem:(const IrxControl *)control {
    NSString *identifier = string(control->identifier), *value = string(control->value);
    if (control->kind == KindLabel) {
        if ([identifier isEqualToString:@"model"]) self.window.title = value;
        else self.window.subtitle = value;
        return;
    }
    NSToolbarItem *item = self.toolbarItems[identifier];
    BOOL new = !item, tabs = control->kind == KindTabs;
    if (new) {
        item = [[NSToolbarItem alloc] initWithItemIdentifier:identifier];
        // Rust decides what can be used.
        item.autovalidates = NO;
        if (tabs) {
            item.view = [self makeControl:control inWindow:WindowMain];
            item.view.identifier = identifier;
        } else {
            item.bordered = YES;
            item.target = self;
            item.action = @selector(activateItem:);
        }
        self.toolbarItems[identifier] = item;
    }
    item.label = string(control->label);
    if (tabs) {
        [self fillTabs:(NSSegmentedControl *)item.view from:control];
        item.view.accessibilityLabel = string(control->label);
    } else {
        item.title = value;
        item.enabled = control->enabled;
        if (@available(macOS 26.0, *)) {
            BOOL primary = control->style == StylePrimary && control->enabled;
            item.style = primary ? NSToolbarItemStyleProminent : NSToolbarItemStylePlain;
            item.backgroundTintColor = primary ? tintColor() : nil;
        }
    }
    if (!new) return;
    NSToolbar *toolbar = self.window.toolbar;
    // The tabs come before the flexible space, a button after it.
    [toolbar insertItemWithItemIdentifier:identifier atIndex:tabs ? 2 : (NSInteger)toolbar.items.count];
}

// Whether the control was in the toolbar.
- (BOOL)removeToolbarItem:(NSString *)identifier {
    if ([identifier isEqualToString:@"model"]) {
        self.window.title = @"Inferrax";
        return YES;
    }
    if ([identifier isEqualToString:@"state"]) {
        self.window.subtitle = @"";
        return YES;
    }
    NSToolbarItem *item = self.toolbarItems[identifier];
    if (!item) return NO;
    NSUInteger place = [self.window.toolbar.items indexOfObjectIdenticalTo:item];
    if (place != NSNotFound) [self.window.toolbar removeItemAtIndex:(NSInteger)place];
    [self.toolbarItems removeObjectForKey:identifier];
    return YES;
}

- (void)fillTabs:(NSSegmentedControl *)tabs from:(const IrxControl *)control {
    NSArray<NSString *> *names = [string(control->options) componentsSeparatedByString:@"\x1f"];
    if (tabs.segmentCount != (NSInteger)names.count) tabs.segmentCount = (NSInteger)names.count;
    for (NSUInteger i = 0; i < names.count; i++) {
        if (![[tabs labelForSegment:(NSInteger)i] isEqualToString:names[i]]) [tabs setLabel:names[i] forSegment:(NSInteger)i];
    }
    tabs.selectedSegment = control->selected;
}

- (void)activate:(NSControl *)sender {
    int64_t number = 0;
    if ([sender isKindOfClass:NSPopUpButton.class]) {
        number = ((NSPopUpButton *)sender).indexOfSelectedItem;
    } else if ([sender isKindOfClass:NSSegmentedControl.class]) {
        number = ((NSSegmentedControl *)sender).selectedSegment;
    } else if ([sender isKindOfClass:NSSwitch.class]) {
        number = ((NSSwitch *)sender).state == NSControlStateValueOn;
    }
    callbacks.event(sender.identifier.UTF8String, "", number);
    if ([sender.identifier hasPrefix:@"copy."]) [self confirmCopy:(NSButton *)sender];
}

- (void)confirmCopy:(NSButton *)button {
    NSImage *before = button.image;
    if ([button.toolTip isEqualToString:@"Copied"]) return;
    NSString *tip = button.toolTip, *title = button.title;
    if (before) {
        button.image = [NSImage imageWithSystemSymbolName:@"checkmark" accessibilityDescription:@"Copied"];
    } else {
        button.title = @"Copied";
    }
    button.toolTip = @"Copied";
    NSAccessibilityPostNotificationWithUserInfo(NSApp, NSAccessibilityAnnouncementRequestedNotification,
                                                @{NSAccessibilityAnnouncementKey: @"Copied"});
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.4 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        button.image = before;
        button.title = title;
        button.toolTip = tip;
    });
}

- (void)activateMenu:(NSMenuItem *)sender {
    // Copying and stopping work without the window. The other items change what it shows.
    NSString *identifier = sender.identifier;
    BOOL quiet = [identifier hasPrefix:@"copy."] || [identifier isEqualToString:@"unload"] || [identifier isEqualToString:@"toggle_notch"];
    if (!quiet) [self showWindow:nil];
    callbacks.event(identifier.UTF8String, "", 0);
}

- (void)controlTextDidChange:(NSNotification *)notification {
    NSTextField *field = notification.object;
    callbacks.event(field.identifier.UTF8String, field.stringValue.UTF8String, 0);
}

// Return and Escape in a text field are sent as 1 and 2.
- (BOOL)control:(NSControl *)control textView:(NSTextView *)editor doCommandBySelector:(SEL)command {
    (void)editor;
    int64_t number = command == @selector(insertNewline:) ? 1 : command == @selector(cancelOperation:) ? 2 : 0;
    if (number == 0) return NO;
    if ([control.identifier isEqualToString:@"log.find"]) {
        BOOL back = (NSApp.currentEvent.modifierFlags & NSEventModifierFlagShift) != 0;
        if (number == 1) callbacks.event(back ? "log.previous" : "log.next", "", 0);
        else callbacks.event("log.find", "", number);
        return YES;
    }
    callbacks.event(control.identifier.UTF8String, "", number);
    // The form for a new model stays in charge of its field. Elsewhere the keys do what they always do.
    return [control.identifier isEqualToString:@"new_model"];
}

// The button in the search field that clears it.
- (void)search:(NSSearchField *)field { callbacks.event(field.identifier.UTF8String, field.stringValue.UTF8String, 0); }

- (NSInteger)numberOfRowsInTableView:(NSTableView *)table {
    return (NSInteger)self.items[table.identifier].count;
}

- (NSView *)tableView:(NSTableView *)table viewForTableColumn:(NSTableColumn *)column row:(NSInteger)row {
    (void)column;
    NSString *item = self.items[table.identifier][(NSUInteger)row];
    if (isHeader(item)) {
        IRXHeaderCell *header = [table makeViewWithIdentifier:@"header" owner:self] ?: [IRXHeaderCell new];
        header.identifier = @"header";
        header.textField.stringValue = [item substringFromIndex:1];
        return header;
    }
    IRXModelCell *cell = [table makeViewWithIdentifier:@"row" owner:self] ?: [IRXModelCell new];
    cell.identifier = @"row";
    [cell show:item];
    return cell;
}

- (CGFloat)tableView:(NSTableView *)table heightOfRow:(NSInteger)row {
    return isHeader(self.items[table.identifier][(NSUInteger)row]) ? 31 : 44;
}

- (BOOL)tableView:(NSTableView *)table shouldSelectRow:(NSInteger)row {
    return !isHeader(self.items[table.identifier][(NSUInteger)row]);
}

- (NSTableRowView *)tableView:(NSTableView *)table rowViewForRow:(NSInteger)row {
    (void)table;
    (void)row;
    return [IRXRow new];
}

- (void)tableViewSelectionDidChange:(NSNotification *)notification {
    NSTableView *table = notification.object;
    NSInteger row = table.selectedRow;
    if (self.updating || row < 0) return;
    // The last part of an item says which model it is.
    NSString *value = [self.items[table.identifier][(NSUInteger)row] componentsSeparatedByString:@"\x1e"].lastObject;
    callbacks.event(table.identifier.UTF8String, value.UTF8String, row);
}

- (NSTextField *)makeLabel:(int32_t)style wrapped:(BOOL)wrapped {
    NSTextField *label = wrapped ? [NSTextField wrappingLabelWithString:@""] : [NSTextField labelWithString:@""];
    label.selectable = style == StyleMono || style == StyleMonoWrapped || (wrapped && style == StyleBody);
    if (!wrapped) label.lineBreakMode = NSLineBreakByTruncatingTail;
    NSFont *font = [NSFont systemFontOfSize:13];
    NSColor *color = NSColor.labelColor;
    switch (style) {
    case StyleSecondary: color = secondaryColor(); break;
    case StyleCaption:
        font = [NSFont systemFontOfSize:11];
        color = secondaryColor();
        break;
    case StyleHeading: font = [NSFont monospacedDigitSystemFontOfSize:13 weight:NSFontWeightSemibold]; break;
    case StyleTitle:
        font = [NSFont systemFontOfSize:15 weight:NSFontWeightSemibold];
        label.lineBreakMode = NSLineBreakByTruncatingMiddle;
        break;
    case StyleMono:
    case StyleMonoWrapped: font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular]; break;
    case StyleHeadline:
        font = [NSFont systemFontOfSize:24 weight:NSFontWeightSemibold];
        label.lineBreakMode = NSLineBreakByTruncatingMiddle;
        break;
    case StylePrimary:
        font = [NSFont systemFontOfSize:11 weight:NSFontWeightSemibold];
        color = accentColor();
        break;
    case StyleEmptyTitle:
        font = [NSFont systemFontOfSize:24 weight:NSFontWeightSemibold];
        label.alignment = NSTextAlignmentCenter;
        break;
    case StyleEmptyText:
        color = secondaryColor();
        label.alignment = NSTextAlignmentCenter;
        break;
    case StyleGood:
    case StyleBusy:
    case StyleBad:
    case StyleQuiet:
        font = [NSFont systemFontOfSize:11];
        color = statusColor(style);
        break;
    default: break;
    }
    label.font = font;
    label.textColor = color;
    return label;
}

- (NSButton *)makeButton:(int32_t)style inWindow:(NSUInteger)index {
    BOOL painted = YES;
    if (@available(macOS 26.0, *)) painted = index == WindowPanel;
    painted = painted && (style == StyleBody || style == StylePrimary);
    IRXButton *button = painted ? [IRXPaintedButton new] : [IRXButton new];
    button.target = self;
    button.action = @selector(activate:);
    if (style == StyleLink || style == StylePlain) {
        BOOL link = style == StyleLink;
        button.bordered = NO;
        button.font = link ? [NSFont systemFontOfSize:12] : [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
        button.contentTintColor = link ? accentColor() : secondaryColor();
        button.alignment = NSTextAlignmentLeft;
        button.imagePosition = NSImageLeading;
        button.imageHugsTitle = YES;
    } else if (style == StyleIcon) {
        button.bezelStyle = NSBezelStyleAccessoryBarAction;
        button.bordered = NO;
        button.imagePosition = NSImageOnly;
        button.contentTintColor = secondaryColor();
    } else if (painted) {
        ((IRXPaintedButton *)button).look = style;
        button.bordered = NO;
    } else {
        button.bezelStyle = NSBezelStylePush;
        if (@available(macOS 26.0, *)) button.borderShape = NSControlBorderShapeCapsule;
    }
    return button;
}

// The size and colour of a system button. The same button can have another size on another page.
- (void)dress:(NSButton *)button for:(const IrxControl *)control {
    if (@available(macOS 26.0, *)) {
        double height = control->frame.size.height;
        BOOL large = height >= 36;
        // Disabled text could not be read on the colour.
        BOOL primary = control->style == StylePrimary && control->enabled;
        button.controlSize = large ? NSControlSizeExtraLarge : height >= 28 ? NSControlSizeLarge : NSControlSizeRegular;
        button.font = [NSFont systemFontOfSize:large ? 15 : 13 weight:primary ? NSFontWeightSemibold : NSFontWeightMedium];
        button.bezelColor = primary ? tintColor() : nil;
    }
}

- (NSView *)makeControl:(const IrxControl *)control inWindow:(NSUInteger)index {
    switch (control->kind) {
    case KindText: {
        NSTextField *field = control->symbol[0] ? [NSSearchField new] : [NSTextField textFieldWithString:@""];
        if (control->symbol[0]) {
            field.target = self;
            field.action = @selector(search:);
        }
        field.delegate = self;
        field.usesSingleLineMode = YES;
        field.cell.scrollable = YES;
        return field;
    }
    case KindPopup: {
        NSPopUpButton *popup = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
        popup.target = self;
        popup.action = @selector(activate:);
        return popup;
    }
    case KindSwitch: {
        NSSwitch *toggle = [NSSwitch new];
        toggle.controlSize = NSControlSizeSmall;
        toggle.target = self;
        toggle.action = @selector(activate:);
        return toggle;
    }
    case KindTabs: {
        NSSegmentedControl *tabs = [NSSegmentedControl new];
        tabs.trackingMode = NSSegmentSwitchTrackingSelectOne;
        tabs.segmentDistribution = NSSegmentDistributionFillEqually;
        tabs.target = self;
        tabs.action = @selector(activate:);
        return tabs;
    }
    case KindButton: return [self makeButton:control->style inWindow:index];
    case KindDrop: return [IRXDrop new];
    case KindList: {
        NSTableView *table = [IRXTable new];
        [table addTableColumn:[[NSTableColumn alloc] initWithIdentifier:@"item"]];
        table.headerView = nil;
        table.rowHeight = 44;
        table.style = NSTableViewStyleSourceList;
        table.backgroundColor = NSColor.clearColor;
        table.allowsEmptySelection = NO;
        table.columnAutoresizingStyle = NSTableViewUniformColumnAutoresizingStyle;
        table.dataSource = self;
        table.delegate = self;
        table.target = self;
        table.doubleAction = @selector(openRow:);
        NSScrollView *scroller = [NSScrollView new];
        scroller.hasVerticalScroller = YES;
        scroller.autohidesScrollers = YES;
        scroller.drawsBackground = NO;
        scroller.automaticallyAdjustsContentInsets = NO;
        scroller.documentView = table;
        return scroller;
    }
    case KindLog: {
        NSScrollView *scroller = [NSScrollView new];
        scroller.hasVerticalScroller = YES;
        scroller.hasHorizontalScroller = YES;
        scroller.autohidesScrollers = YES;
        scroller.drawsBackground = NO;
        NSTextView *log = [[NSTextView alloc] initWithFrame:NSMakeRect(0, 0, 100, 100)];
        log.editable = NO;
        log.richText = NO;
        log.drawsBackground = NO;
        log.textContainerInset = NSMakeSize(8, 10);
        log.font = [NSFont monospacedSystemFontOfSize:11 weight:NSFontWeightRegular];
        log.textColor = NSColor.labelColor;
        // The engine prints tables, which only line up without wrapping.
        log.horizontallyResizable = YES;
        log.verticallyResizable = YES;
        log.maxSize = NSMakeSize(CGFLOAT_MAX, CGFLOAT_MAX);
        log.textContainer.widthTracksTextView = NO;
        log.textContainer.size = NSMakeSize(CGFLOAT_MAX, CGFLOAT_MAX);
        scroller.documentView = log;
        return scroller;
    }
    case KindScroll: {
        NSScrollView *scroller = [NSScrollView new];
        scroller.hasVerticalScroller = YES;
        scroller.autohidesScrollers = YES;
        scroller.drawsBackground = NO;
        scroller.automaticallyAdjustsContentInsets = NO;
        scroller.documentView = [IRXFlippedView new];
        return scroller;
    }
    case KindGroup:
    case KindLine: {
        IRXBox *box = [IRXBox new];
        box.style = control->style;
        box.kind = control->kind;
        return box;
    }
    case KindFloat: return [IRXFloat new];
    case KindCanvas: return [IRXCanvas new];
    default: return [self makeLabel:control->style wrapped:control->selected == 1];
    }
}

- (void)putMenuItem:(const IrxControl *)control {
    NSString *identifier = string(control->identifier);
    NSMenuItem *item = self.menuItems[identifier];
    if (!item) {
        NSMenu *menu = self.menus[string(control->parent)];
        item = [menu addItemWithTitle:@"" action:@selector(activateMenu:) keyEquivalent:string(control->symbol)];
        item.target = self;
        item.identifier = identifier;
        self.menuItems[identifier] = item;
    }
    item.title = string(control->value);
    item.enabled = control->enabled;
    item.state = control->selected > 0 ? NSControlStateValueOn : NSControlStateValueOff;
}

- (void)putRows:(NSArray<NSString *> *)rows selected:(NSInteger)selected inTable:(NSTableView *)table {
    NSArray<NSString *> *before = self.items[table.identifier];
    self.items[table.identifier] = rows;
    BOOL regrouped = before.count != rows.count;
    for (NSUInteger row = 0; !regrouped && row < rows.count; row++) regrouped = isHeader(before[row]) != isHeader(rows[row]);
    if (regrouped) {
        [table reloadData];
    } else {
        for (NSUInteger row = 0; row < rows.count; row++) {
            if ([before[row] isEqualToString:rows[row]]) continue;
            [table reloadDataForRowIndexes:[NSIndexSet indexSetWithIndex:row] columnIndexes:[NSIndexSet indexSetWithIndex:0]];
        }
    }
    if (selected < 0) {
        [table deselectAll:nil];
    } else if (table.selectedRow != selected) {
        [table selectRowIndexes:[NSIndexSet indexSetWithIndex:(NSUInteger)selected] byExtendingSelection:NO];
        [table scrollRowToVisible:selected];
    }
}

// Colour every match, the current one more than the others.
- (void)markMatchesIn:(NSTextView *)log reveal:(BOOL)reveal {
    NSString *text = log.string;
    NSInteger place = 0;
    NSRange current = NSMakeRange(NSNotFound, 0);
    NSRange rest = NSMakeRange(0, text.length);
    [log.layoutManager removeTemporaryAttribute:NSBackgroundColorAttributeName forCharacterRange:rest];
    while (self.term.length > 0) {
        NSRange match = [text rangeOfString:self.term options:NSCaseInsensitiveSearch range:rest];
        if (match.location == NSNotFound) break;
        BOOL chosen = place++ == self.place;
        if (chosen) current = match;
        [log.layoutManager addTemporaryAttribute:NSBackgroundColorAttributeName
                                           value:chosen ? [accentColor() colorWithAlphaComponent:0.4] : washColor()
                               forCharacterRange:match];
        rest = NSMakeRange(NSMaxRange(match), text.length - NSMaxRange(match));
    }
    if (!reveal || current.location == NSNotFound) return;
    [log scrollRangeToVisible:current];
    [log showFindIndicatorForRange:current];
}

- (void)wrap:(BOOL)wrapped log:(NSTextView *)log in:(NSScrollView *)scroller {
    if (log.textContainer.widthTracksTextView == wrapped) return;
    double width = scroller.contentSize.width;
    log.horizontallyResizable = !wrapped;
    log.autoresizingMask = wrapped ? NSViewWidthSizable : NSViewNotSizable;
    if (wrapped) [log setFrameSize:NSMakeSize(width, log.frame.size.height)];
    log.textContainer.size = NSMakeSize(wrapped ? width - 2 * log.textContainerInset.width : CGFLOAT_MAX, CGFLOAT_MAX);
    log.textContainer.widthTracksTextView = wrapped;
    [log sizeToFit];
}

- (void)putLog:(const IrxControl *)control in:(NSScrollView *)scroller {
    NSTextView *log = scroller.documentView;
    NSString *text = string(control->value), *term = string(control->placeholder);
    [self wrap:control->selected == 1 log:log in:scroller];
    NSInteger place = string(control->options).integerValue;
    BOOL changed = ![log.string isEqualToString:text];
    BOOL searched = ![term isEqualToString:self.term] || place != self.place;
    self.term = term;
    self.place = place;
    [self putLogText:text in:scroller];
    if (changed || searched) [self markMatchesIn:log reveal:searched];
}

- (void)putLogText:(NSString *)text in:(NSScrollView *)scroller {
    NSTextView *log = scroller.documentView;
    NSString *before = log.string;
    if ([before isEqualToString:text]) return;
    NSPoint at = scroller.contentView.bounds.origin;
    BOOL atEnd = NSMaxY(scroller.contentView.bounds) >= NSMaxY(log.frame) - 24;
    NSDictionary *attributes = @{NSFontAttributeName: log.font, NSForegroundColorAttributeName: NSColor.labelColor};
    if (before.length > 0 && [text hasPrefix:before]) {
        // Adding only the new lines keeps what the user has selected.
        NSAttributedString *added = [[NSAttributedString alloc] initWithString:[text substringFromIndex:before.length] attributes:attributes];
        [log.textStorage appendAttributedString:added];
    } else {
        [log.textStorage setAttributedString:[[NSAttributedString alloc] initWithString:text attributes:attributes]];
        if (!atEnd) [log scrollPoint:at];
    }
    if (!atEnd) return;
    [log.layoutManager ensureLayoutForTextContainer:log.textContainer];
    [log sizeToFit];
    [scroller.contentView scrollToPoint:NSMakePoint(at.x, MAX(0, NSMaxY(log.frame) - scroller.contentView.bounds.size.height))];
    [scroller reflectScrolledClipView:scroller.contentView];
}

- (NSView *)viewFor:(const IrxControl *)control inWindow:(NSUInteger)index {
    NSString *identifier = string(control->identifier);
    NSMutableDictionary<NSString *, NSView *> *views = self.views[index];
    // A control that changes its kind, look or place is made again.
    NSString *shape = [NSString stringWithFormat:@"%d %d %d %s", control->kind, control->style,
                                                 control->kind == KindLabel && control->selected == 1, control->parent];
    NSString *key = [NSString stringWithFormat:@"%lu %@", index, identifier];
    NSView *view = views[identifier];
    if (view && [self.shapes[key] isEqualToString:shape]) return view;
    [view removeFromSuperview];
    view = [self makeControl:control inWindow:index];
    view.identifier = identifier;
    views[identifier] = view;
    self.shapes[key] = shape;
    NSView *parent = index == WindowMain          ? self.page
                     : index == WindowDialog      ? self.dialog.contentView
                     : index == WindowPreferences ? self.preferences.contentView
                                                  : self.panel.contentView;
    if ([self isInSidebar:control]) {
        parent = self.sidebar;
        parent.needsLayout = YES;
    } else if (control->parent[0]) {
        NSView *holder = views[string(control->parent)];
        BOOL floats = [holder isKindOfClass:IRXFloat.class];
        parent = floats ? ((IRXFloat *)holder).content : ((NSScrollView *)holder).documentView;
    }
    BOOL background = control->kind == KindGroup || control->kind == KindLine || control->kind == KindDrop;
    if (background && control->kind != KindLine) {
        [parent addSubview:view positioned:NSWindowBelow relativeTo:nil];
    } else {
        [parent addSubview:view];
    }
    return view;
}

- (BOOL)isInSidebar:(const IrxControl *)control { return strcmp(control->parent, "sidebar") == 0; }

- (void)put:(const IrxControl *)control inWindow:(int32_t)index {
    if (strcmp(control->parent, "toolbar") == 0) {
        [self putToolbarItem:control];
        return;
    }
    NSString *identifier = string(control->identifier);
    NSString *value = string(control->value);
    NSArray<NSString *> *options = control->options[0] ? [string(control->options) componentsSeparatedByString:@"\x1f"] : @[];
    self.updating = YES;
    NSView *view = [self viewFor:control inWindow:(NSUInteger)index];
    // Text fields without a border draw their text two points inside their frame.
    NSRect frame = control->kind == KindLabel ? NSInsetRect(control->frame, -2, 0) : control->frame;
    if (![self isInSidebar:control] && !NSEqualRects(view.frame, frame)) view.frame = frame;
    NSView *named = view;
    if ([view isKindOfClass:NSControl.class] && ((NSControl *)view).enabled != control->enabled) {
        ((NSControl *)view).enabled = control->enabled;
    }
    switch (control->kind) {
    case KindText: {
        NSTextField *field = (NSTextField *)view;
        field.placeholderString = string(control->placeholder);
        if (![field.stringValue isEqualToString:value]) field.stringValue = value;
        break;
    }
    case KindPopup: {
        NSPopUpButton *popup = (NSPopUpButton *)view;
        if (![popup.itemTitles isEqualToArray:options]) {
            [popup removeAllItems];
            [popup addItemsWithTitles:options];
        }
        [popup selectItemAtIndex:control->selected];
        break;
    }
    case KindSwitch: {
        NSControlStateValue state = control->selected > 0 ? NSControlStateValueOn : NSControlStateValueOff;
        if (((NSSwitch *)view).state != state) ((NSSwitch *)view).state = state;
        break;
    }
    case KindTabs:
        [self fillTabs:(NSSegmentedControl *)view from:control];
        break;
    case KindButton: {
        NSButton *button = (NSButton *)view;
        // A button that was just used to copy says so for a moment.
        BOOL copied = [button.toolTip isEqualToString:@"Copied"];
        if (!copied) button.title = value;
        BOOL filled = control->style == StyleBody || control->style == StylePrimary;
        if (filled && ![button isKindOfClass:IRXPaintedButton.class]) [self dress:button for:control];
        // Return presses the main button of a dialog.
        if (index == WindowDialog && control->style == StylePrimary) button.keyEquivalent = @"\r";
        if (control->symbol[0] && !copied) {
            button.image = [NSImage imageWithSystemSymbolName:string(control->symbol) accessibilityDescription:string(control->label)];
        }
        break;
    }
    case KindList: {
        NSTableView *table = ((NSScrollView *)view).documentView;
        table.identifier = identifier;
        named = table;
        ((IRXTable *)table).commands = control->placeholder[0] ? [string(control->placeholder) componentsSeparatedByString:@"\x1f"] : @[];
        [self putRows:options selected:control->selected inTable:table];
        break;
    }
    case KindLog:
        named = ((NSScrollView *)view).documentView;
        [self putLog:control in:(NSScrollView *)view];
        break;
    case KindDrop:
        ((IRXDrop *)view).text = value;
        break;
    case KindScroll: {
        NSScrollView *scroller = (NSScrollView *)view;
        [scroller.documentView setFrameSize:NSMakeSize(scroller.contentSize.width, MAX(control->selected, scroller.contentSize.height))];
        break;
    }
    case KindCanvas:
        ((IRXCanvas *)view).readable = control->selected == 1;
        view.accessibilityElement = YES;
        view.accessibilityRole = NSAccessibilityImageRole;
        view.accessibilityValue = [value isEqualToString:@"—"] ? @"No data yet" : value;
        view.needsDisplay = YES;
        break;
    case KindLabel:
        if (![((NSTextField *)view).stringValue isEqualToString:value]) ((NSTextField *)view).stringValue = value;
        break;
    default: break;
    }
    if (![view.toolTip isEqualToString:@"Copied"]) view.toolTip = control->tip[0] ? string(control->tip) : nil;
    // Text labels are read out by their own content.
    if (control->label[0] && control->kind != KindLabel) named.accessibilityLabel = string(control->label);
    self.updating = NO;
}

- (void)remove:(NSString *)identifier fromWindow:(int32_t)index {
    if (index == WindowMenu) {
        NSMenuItem *item = self.menuItems[identifier];
        [item.menu removeItem:item];
        [self.menuItems removeObjectForKey:identifier];
        return;
    }
    if (index == WindowMain && [self removeToolbarItem:identifier]) return;
    NSMutableDictionary<NSString *, NSView *> *views = self.views[(NSUInteger)index];
    [views[identifier] removeFromSuperview];
    [views removeObjectForKey:identifier];
    // A new list with the same name starts empty.
    [self.items removeObjectForKey:identifier];
}

// Let the panel grow out of the notch.
- (void)unfoldPanelFrom:(NSRect)before {
    NSRect now = self.panel.frame;
    CALayer *layer = self.panel.contentView.layer;
    BOOL grows = now.size.height > before.size.height && before.size.height > 0;
    if (!grows || NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion) {
        layer.mask = nil;
        return;
    }
    double inset = (now.size.width - before.size.width) / 2;
    double y = layer.geometryFlipped || self.panel.contentView.flipped ? 0 : now.size.height - before.size.height;
    CGPathRef (^shape)(CGRect, double) = ^(CGRect rect, double radius) {
        return CGPathCreateWithRoundedRect(rect, radius, radius, NULL);
    };
    CGPathRef from = shape(CGRectMake(inset, y - 24, before.size.width, before.size.height + 24), 12);
    CGPathRef to = shape(CGRectMake(0, y - 24, now.size.width, now.size.height + 24), 20);
    CAShapeLayer *mask = [CAShapeLayer layer];
    mask.frame = CGRectMake(0, 0, now.size.width, now.size.height);
    mask.path = to;
    CABasicAnimation *unfold = [CABasicAnimation animationWithKeyPath:@"path"];
    unfold.fromValue = (__bridge id)from;
    unfold.toValue = (__bridge id)to;
    unfold.duration = 0.22;
    unfold.timingFunction = [CAMediaTimingFunction functionWithControlPoints:0.2 :0.9 :0.3 :1];
    [mask addAnimation:unfold forKey:@"unfold"];
    layer.mask = mask;
    CGPathRelease(from);
    CGPathRelease(to);
}

@end

void irx_run(const IrxCallbacks *given, double width, double height, double minWidth, double minHeight, double minPage, double interval) {
    @autoreleasepool {
        callbacks = *given;
        NSApplication *app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        controller = [IRXController new];
        controller.size = NSMakeSize(width, height);
        controller.minimum = NSMakeSize(minWidth, minHeight);
        controller.smallestPage = minPage;
        controller.interval = interval;
        app.delegate = controller;
        [app run];
    }
}

void irx_put(int32_t window, const IrxControl *control) {
    @autoreleasepool {
        if (window == WindowMenu) {
            [controller putMenuItem:control];
        } else {
            [controller put:control inWindow:window];
        }
    }
}

void irx_remove(int32_t window, const char *identifier) {
    @autoreleasepool {
        [controller remove:string(identifier) fromWindow:window];
    }
}

void irx_fade_page(void) {
    if (NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion) return;
    CATransition *fade = [CATransition animation];
    fade.type = kCATransitionFade;
    fade.duration = 0.18;
    fade.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseOut];
    [controller.page.layer addAnimation:fade forKey:@"page"];
}

void irx_show_panel(CGRect frame, bool visible) {
    IRXPanel *panel = controller.panel;
    if (!visible) {
        if (panel.visible) [panel orderOut:nil];
        return;
    }
    if (!NSEqualRects(panel.frame, frame)) {
        NSRect before = panel.visible ? panel.frame : NSZeroRect;
        [panel setFrame:frame display:NO];
        [controller unfoldPanelFrom:before];
    }
    if (!panel.visible) [panel orderFrontRegardless];
}

void irx_show_dialog(double width, double height, bool visible) {
    NSWindow *dialog = controller.dialog;
    if (!visible) {
        if (dialog.sheetParent) {
            [dialog.sheetParent endSheet:dialog];
            [dialog orderOut:nil];
        }
        return;
    }
    NSSize size = NSMakeSize(width, height);
    if (!NSEqualSizes(dialog.contentView.frame.size, size)) {
        // It hangs from the top of the window, so that edge stays where it is.
        NSRect frame = [dialog frameRectForContentRect:NSMakeRect(0, 0, width, height)];
        frame.origin = NSMakePoint(NSMidX(dialog.frame) - frame.size.width / 2, NSMaxY(dialog.frame) - frame.size.height);
        [dialog setFrame:frame display:NO];
    }
    if (!dialog.sheetParent) {
        [controller showWindow:nil];
        [controller.window beginSheet:dialog completionHandler:nil];
    }
}

void irx_show_preferences(double width, double height, bool visible) {
    NSWindow *window = controller.preferences;
    BOOL shown = controller.preferencesShown;
    controller.preferencesShown = visible;
    if (!visible) {
        if (shown) [window orderOut:nil];
        return;
    }
    if (!NSEqualSizes(window.contentView.frame.size, NSMakeSize(width, height))) {
        // The title bar stays where it is.
        NSRect frame = [window frameRectForContentRect:NSMakeRect(0, 0, width, height)];
        frame.origin = NSMakePoint(window.frame.origin.x, NSMaxY(window.frame) - frame.size.height);
        [window setFrame:frame display:YES];
    }
    if (shown) return;
    [window center];
    [window makeKeyAndOrderFront:nil];
}

bool irx_reduce_motion(void) { return NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion; }

bool irx_is_active(void) { return NSApp.active; }

bool irx_pointer_in_panel(void) {
    return NSPointInRect(NSEvent.mouseLocation, NSInsetRect(controller.panel.frame, -1, -1));
}

int32_t irx_screens(IrxScreen *out, int32_t capacity) {
    int32_t count = 0;
    for (NSScreen *screen in NSScreen.screens) {
        if (count == capacity) break;
        out[count++] = (IrxScreen){
            .frame = screen.frame,
            .visible = screen.visibleFrame,
            .left = screen.auxiliaryTopLeftArea,
            .right = screen.auxiliaryTopRightArea,
            .safeTop = screen.safeAreaInsets.top,
        };
    }
    return count;
}

void irx_pick(int32_t purpose, bool folders, const char *message) {
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseFiles = YES;
    panel.canChooseDirectories = folders;
    panel.allowsMultipleSelection = NO;
    panel.message = string(message);
    [panel beginWithCompletionHandler:^(NSModalResponse response) {
        callbacks.picked(purpose, response == NSModalResponseOK ? panel.URL.path.UTF8String : NULL);
    }];
}

void irx_reveal(const char *path) {
    [NSWorkspace.sharedWorkspace activateFileViewerSelectingURLs:@[[NSURL fileURLWithPath:string(path)]]];
}

void irx_copy(const char *text) {
    [NSPasteboard.generalPasteboard clearContents];
    [NSPasteboard.generalPasteboard setString:string(text) forType:NSPasteboardTypeString];
}

void irx_confirm(const char *identifier, const char *title, const char *text, const char *button) {
    NSString *event = string(identifier);
    NSAlert *alert = [NSAlert new];
    alert.messageText = string(title);
    alert.informativeText = string(text);
    [alert addButtonWithTitle:string(button)].hasDestructiveAction = YES;
    [alert addButtonWithTitle:@"Cancel"];
    alert.window.preventsApplicationTerminationWhenModal = NO;
    [alert beginSheetModalForWindow:controller.window completionHandler:^(NSModalResponse response) {
        if (response == NSAlertFirstButtonReturn) callbacks.event(event.UTF8String, "", 0);
    }];
}

void irx_focus(const char *identifier) {
    for (NSNumber *index in @[@(WindowDialog), @(WindowMain)]) {
        NSView *view = controller.views[index.unsignedIntegerValue][string(identifier)];
        if (!view) continue;
        [view.window makeFirstResponder:view];
        return;
    }
}

void irx_show_window(void) { [controller showWindow:nil]; }

void irx_terminate(void) { [NSApp terminate:nil]; }
