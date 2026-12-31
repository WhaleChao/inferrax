//! A small drawing surface over CoreGraphics and CoreText. The origin is at the bottom left.

use crate::geometry::Rect;
use std::ffi::c_void;
use std::ptr::null;

pub type Color = [f64; 4];

type Ref = *const c_void;
type Context = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Transform([f64; 6]);

#[repr(C)]
struct Opaque([u8; 0]);

unsafe extern "C" {
    fn CGColorSpaceCreateDeviceRGB() -> Ref;
    fn CGColorSpaceRelease(space: Ref);
    fn CGBitmapContextCreate(
        data: *mut c_void,
        width: usize,
        height: usize,
        bits: usize,
        row_bytes: usize,
        space: Ref,
        info: u32,
    ) -> Context;
    fn CGBitmapContextGetData(context: Context) -> *mut c_void;
    fn CGContextRelease(context: Context);
    fn CGContextFlush(context: Context);
    fn CGContextSetRGBFillColor(context: Context, r: f64, g: f64, b: f64, a: f64);
    fn CGContextSetRGBStrokeColor(context: Context, r: f64, g: f64, b: f64, a: f64);
    fn CGContextSetLineWidth(context: Context, width: f64);
    fn CGContextSetLineJoin(context: Context, join: i32);
    fn CGContextSetLineCap(context: Context, cap: i32);
    fn CGContextBeginPath(context: Context);
    fn CGContextMoveToPoint(context: Context, x: f64, y: f64);
    fn CGContextAddLineToPoint(context: Context, x: f64, y: f64);
    fn CGContextAddArcToPoint(context: Context, x1: f64, y1: f64, x2: f64, y2: f64, radius: f64);
    fn CGContextClosePath(context: Context);
    fn CGContextStrokePath(context: Context);
    fn CGContextFillPath(context: Context);
    fn CGContextFillRect(context: Context, rect: Rect);
    fn CGContextSetTextMatrix(context: Context, matrix: Transform);
    fn CGContextSetTextPosition(context: Context, x: f64, y: f64);

    static kCFTypeDictionaryKeyCallBacks: Opaque;
    static kCFTypeDictionaryValueCallBacks: Opaque;
    static kCFBooleanTrue: Ref;
    fn CFRelease(object: Ref);
    fn CFStringCreateWithBytes(alloc: Ref, bytes: *const u8, len: isize, encoding: u32, external: u8) -> Ref;
    fn CFDictionaryCreate(
        alloc: Ref,
        keys: *const Ref,
        values: *const Ref,
        count: isize,
        key_callbacks: *const Opaque,
        value_callbacks: *const Opaque,
    ) -> Ref;
    fn CFAttributedStringCreate(alloc: Ref, text: Ref, attributes: Ref) -> Ref;

    static kCTFontAttributeName: Ref;
    static kCTForegroundColorFromContextAttributeName: Ref;
    fn CTFontCreateUIFontForLanguage(kind: u32, size: f64, language: Ref) -> Ref;
    fn CTFontCopyFontDescriptor(font: Ref) -> Ref;
    fn CTFontDescriptorCreateCopyWithFeature(descriptor: Ref, kind: Ref, selector: Ref) -> Ref;
    fn CTFontCreateWithFontDescriptor(descriptor: Ref, size: f64, matrix: Ref) -> Ref;
    fn CFNumberCreate(alloc: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CTTypesetterCreateWithAttributedString(text: Ref) -> Ref;
    fn CTTypesetterSuggestLineBreak(typesetter: Ref, start: isize, width: f64) -> isize;
    fn CTLineCreateWithAttributedString(text: Ref) -> Ref;
    fn CTLineCreateTruncatedLine(line: Ref, width: f64, kind: u32, token: Ref) -> Ref;
    fn CTLineGetTypographicBounds(line: Ref, ascent: *mut f64, descent: *mut f64, leading: *mut f64) -> f64;
    fn CTLineDraw(line: Ref, context: Context);
}

const UTF8: u32 = 0x0800_0100;
const SYSTEM_FONT: u32 = 2;
const BOLD_SYSTEM_FONT: u32 = 3;
const TRUNCATE_END: u32 = 1;
const PREMULTIPLIED_LAST: u32 = 1;
const ROUND: i32 = 1;
const CF_INT32: isize = 3;
/// `kNumberSpacingType` and `kMonospacedNumbersSelector`.
const EQUAL_DIGITS: (i32, i32) = (6, 0);

/// A CoreFoundation object released on drop.
struct Owned(Ref);

impl Owned {
    fn new(object: Ref) -> Option<Self> {
        (!object.is_null()).then_some(Self(object))
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: `new` only accepts objects this code owns.
        unsafe { CFRelease(self.0) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy, Debug)]
pub struct TextStyle {
    pub size: f64,
    pub bold: bool,
    pub color: Color,
    pub align: Align,
    /// Longer text is cut with an ellipsis or dropped if nothing fits.
    pub max_width: f64,
}

/// Draws into a CoreGraphics context that outlives it.
pub struct Canvas {
    context: Context,
}

impl Canvas {
    /// # Safety
    /// `context` must be a valid `CGContextRef` for as long as the canvas is used.
    pub unsafe fn from_raw(context: *mut c_void) -> Self {
        Self { context }
    }

    pub fn fill_rect(&self, rect: Rect, color: Color) {
        self.fill_color(color);
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe { CGContextFillRect(self.context, rect) };
    }

    /// Fill a rectangle with separate radii for the top and bottom corners.
    pub fn fill_rounded(&self, rect: Rect, top: f64, bottom: f64, color: Color) {
        let (left, right, low, high) = (rect.x, rect.x + rect.w, rect.y, rect.y + rect.h);
        self.fill_color(color);
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe {
            CGContextBeginPath(self.context);
            CGContextMoveToPoint(self.context, rect.mid_x(), low);
            CGContextAddArcToPoint(self.context, right, low, right, high, bottom);
            CGContextAddArcToPoint(self.context, right, high, left, high, top);
            CGContextAddArcToPoint(self.context, left, high, left, low, top);
            CGContextAddArcToPoint(self.context, left, low, right, low, bottom);
            CGContextClosePath(self.context);
            CGContextFillPath(self.context);
        }
    }

    pub fn stroke_line(&self, points: &[(f64, f64)], width: f64, color: Color) {
        if points.len() < 2 {
            return;
        }
        let [r, g, b, a] = color;
        self.path(points);
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe {
            CGContextSetRGBStrokeColor(self.context, r, g, b, a);
            CGContextSetLineWidth(self.context, width);
            CGContextSetLineJoin(self.context, ROUND);
            CGContextSetLineCap(self.context, ROUND);
            CGContextStrokePath(self.context);
        }
    }

    pub fn fill_polygon(&self, points: &[(f64, f64)], color: Color) {
        if points.len() < 3 {
            return;
        }
        self.fill_color(color);
        self.path(points);
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe { CGContextFillPath(self.context) };
    }

    /// Draw one line of text with its baseline at `y`. Returns the width it takes.
    pub fn text(&self, text: &str, x: f64, y: f64, style: TextStyle) -> f64 {
        let Some(line) = text_line(text, style) else {
            return 0.0;
        };
        self.fill_color(style.color);
        // SAFETY: the line and the context are valid, and null outputs are allowed.
        unsafe {
            let width = CTLineGetTypographicBounds(
                line.0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let x = match style.align {
                Align::Left => x,
                Align::Center => x - width / 2.0,
                Align::Right => x - width,
            };
            CGContextSetTextMatrix(self.context, Transform([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
            CGContextSetTextPosition(self.context, x, y);
            CTLineDraw(line.0, self.context);
            width
        }
    }

    fn fill_color(&self, [r, g, b, a]: Color) {
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe { CGContextSetRGBFillColor(self.context, r, g, b, a) };
    }

    fn path(&self, points: &[(f64, f64)]) {
        // SAFETY: the context is valid by the contract of `from_raw`.
        unsafe {
            CGContextBeginPath(self.context);
            for (i, &(x, y)) in points.iter().enumerate() {
                if i == 0 {
                    CGContextMoveToPoint(self.context, x, y);
                } else {
                    CGContextAddLineToPoint(self.context, x, y);
                }
            }
        }
    }
}

/// The system font. Its digits are equally wide, so a changing number does not wobble.
fn font(size: f64, bold: bool) -> Option<Owned> {
    // SAFETY: every object is checked for null and released by `Owned`.
    unsafe {
        let kind = if bold { BOLD_SYSTEM_FONT } else { SYSTEM_FONT };
        let plain = Owned::new(CTFontCreateUIFontForLanguage(kind, size, null()))?;
        let number = |value: i32| Owned::new(CFNumberCreate(null(), CF_INT32, (&raw const value).cast()));
        let (feature, selector) = (number(EQUAL_DIGITS.0)?, number(EQUAL_DIGITS.1)?);
        let descriptor = Owned::new(CTFontCopyFontDescriptor(plain.0))?;
        let descriptor =
            Owned::new(CTFontDescriptorCreateCopyWithFeature(descriptor.0, feature.0, selector.0))?;
        Owned::new(CTFontCreateWithFontDescriptor(descriptor.0, size, null()))
    }
}

fn attributed(text: &str, font: &Owned) -> Option<Owned> {
    // SAFETY: every object is checked for null and released by `Owned`. The dictionary retains
    // its keys and values, and the arrays outlive the call that reads them.
    unsafe {
        let string = Owned::new(CFStringCreateWithBytes(
            null(),
            text.as_ptr(),
            text.len() as isize,
            UTF8,
            0,
        ))?;
        let keys = [kCTFontAttributeName, kCTForegroundColorFromContextAttributeName];
        let values = [font.0, kCFBooleanTrue];
        let attributes = Owned::new(CFDictionaryCreate(
            null(),
            keys.as_ptr(),
            values.as_ptr(),
            2,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        ))?;
        Owned::new(CFAttributedStringCreate(null(), string.0, attributes.0))
    }
}

fn text_line(text: &str, style: TextStyle) -> Option<Owned> {
    let font = font(style.size, style.bold)?;
    let (text, ellipsis) = (attributed(text, &font)?, attributed("…", &font)?);
    // SAFETY: the inputs are valid, and every object is checked for null and released.
    unsafe {
        let line = Owned::new(CTLineCreateWithAttributedString(text.0))?;
        let token = Owned::new(CTLineCreateWithAttributedString(ellipsis.0))?;
        Owned::new(CTLineCreateTruncatedLine(line.0, style.max_width, TRUNCATE_END, token.0))
    }
}

/// The number of lines that text takes when it wraps at `width`.
/// Explicit line breaks count as well.
pub fn wrapped_lines(text: &str, size: f64, bold: bool, width: f64) -> usize {
    let count = |text: &str| -> Option<usize> {
        let text_utf16 = text.encode_utf16().count() as isize;
        let text = attributed(text, &font(size, bold)?)?;
        // SAFETY: the typesetter is valid and the start stays inside the text.
        unsafe {
            let typesetter = Owned::new(CTTypesetterCreateWithAttributedString(text.0))?;
            let (mut start, mut lines) = (0, 0);
            while start < text_utf16 {
                start += CTTypesetterSuggestLineBreak(typesetter.0, start, width).max(1);
                lines += 1;
            }
            Some(lines)
        }
    };
    text.lines().map(|line| count(line).unwrap_or(1).max(1)).sum::<usize>().max(1)
}

/// The width that text takes on one line, in whole points.
pub fn text_width(text: &str, size: f64, bold: bool) -> f64 {
    let measure = || -> Option<f64> {
        let text = attributed(text, &font(size, bold)?)?;
        // SAFETY: the line is valid, and null outputs are allowed.
        unsafe {
            let line = Owned::new(CTLineCreateWithAttributedString(text.0))?;
            let none = std::ptr::null_mut;
            Some(CTLineGetTypographicBounds(line.0, none(), none(), none()))
        }
    };
    measure().unwrap_or(0.0).ceil()
}

/// An off-screen RGBA image.
pub struct Bitmap {
    context: Context,
    width: usize,
    height: usize,
}

impl Bitmap {
    pub fn new(width: usize, height: usize) -> Option<Self> {
        // SAFETY: with null data CoreGraphics allocates and owns the pixels.
        let context = unsafe {
            let space = CGColorSpaceCreateDeviceRGB();
            let context = CGBitmapContextCreate(
                std::ptr::null_mut(),
                width,
                height,
                8,
                width * 4,
                space,
                PREMULTIPLIED_LAST,
            );
            CGColorSpaceRelease(space);
            context
        };
        (!context.is_null()).then_some(Self { context, width, height })
    }

    pub fn canvas(&self) -> Canvas {
        Canvas { context: self.context }
    }

    /// Copy of the pixels, four bytes each, top row first.
    pub fn pixels(&self) -> Vec<[u8; 4]> {
        // SAFETY: the context owns `width * height * 4` initialised bytes.
        let bytes = unsafe {
            CGContextFlush(self.context);
            let data = CGBitmapContextGetData(self.context).cast::<u8>();
            std::slice::from_raw_parts(data, self.width * self.height * 4)
        };
        bytes.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
    }
}

impl Drop for Bitmap {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the context.
        unsafe { CGContextRelease(self.context) };
    }
}
