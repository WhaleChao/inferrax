use inferrax_app::geometry::Rect;
use inferrax_app::notch::{NotchLayout, NotchPanel, Screen};

/// A 14-inch MacBook Pro display.
fn macbook() -> Screen {
    Screen {
        frame: Rect::new(0.0, 0.0, 1512.0, 982.0),
        visible: Rect::new(0.0, 0.0, 1512.0, 944.0),
        left: Rect::new(0.0, 950.0, 663.0, 32.0),
        right: Rect::new(848.0, 950.0, 664.0, 32.0),
        safe_top: 32.0,
    }
}

/// A MacBook Pro with a Dynamic Island, as macOS 27.3 reports it.
fn island() -> Screen {
    Screen {
        frame: Rect::new(0.0, 0.0, 2064.0, 1347.0),
        visible: Rect::new(0.0, 0.0, 2064.0, 1293.0),
        left: Rect::new(0.0, 1299.5, 997.0, 47.5),
        right: Rect::new(1067.0, 1299.5, 997.0, 47.5),
        safe_top: 47.5,
    }
}

/// An external display to the left of the MacBook, a bit higher up.
fn external() -> Screen {
    Screen {
        frame: Rect::new(-2560.0, 200.0, 2560.0, 1440.0),
        visible: Rect::new(-2560.0, 200.0, 2560.0, 1415.0),
        ..Screen::default()
    }
}

fn top(rect: Rect) -> f64 {
    rect.y + rect.h
}

#[test]
fn is_centred_on_the_notch_in_both_sizes() {
    let screen = macbook();
    let notch = screen.notch().unwrap();
    assert_eq!(notch, Rect::new(663.0, 950.0, 185.0, 32.0));
    let compact = NotchLayout::new(&screen, false, true).unwrap();
    let expanded = NotchLayout::new(&screen, true, true).unwrap();
    for layout in [compact, expanded] {
        assert_eq!(layout.frame.mid_x(), notch.mid_x());
        assert_eq!(top(layout.frame), 982.0);
        assert_eq!(layout.header, 32.0);
        assert_eq!(layout.notch_width, 185.0);
    }
    assert_eq!(compact.frame.h, 32.0, "compact stays beside the notch");
    assert!(compact.frame.w > notch.w + 150.0, "there is room on both sides");
    assert!(expanded.frame.h > compact.frame.h && expanded.frame.w >= compact.frame.w);
}

#[test]
fn tells_the_two_kinds_of_notch_apart() {
    // Every scaled resolution keeps the shares.
    let scaled = |screen: Screen, by: f64| {
        let rect = |r: Rect| Rect::new(r.x * by, r.y * by, r.w * by, r.h * by);
        Screen {
            frame: rect(screen.frame),
            visible: rect(screen.visible),
            left: rect(screen.left),
            right: rect(screen.right),
            safe_top: screen.safe_top * by,
        }
    };
    for by in [0.65, 1.0, 1.3] {
        assert!(scaled(macbook(), by).has_classic_notch());
        assert!(!scaled(island(), by).has_classic_notch());
    }
    assert!(!external().has_classic_notch());
    let mut panel = NotchPanel::default();
    for (screens, classic, has_island) in [
        (vec![external(), macbook()], true, false),
        (vec![island(), external()], false, true),
        (vec![external()], false, false),
    ] {
        panel.set_screens(screens);
        assert_eq!((panel.classic(), panel.island()), (classic, has_island));
    }
}

#[test]
fn falls_back_to_a_top_centre_pill() {
    let screen = external();
    assert_eq!(screen.notch(), None);
    for expanded in [false, true] {
        let layout = NotchLayout::new(&screen, expanded, true).unwrap();
        assert_eq!(layout.frame.mid_x(), -1280.0);
        assert_eq!(layout.notch_width, 0.0);
        assert!(top(layout.frame) <= top(screen.visible), "it covers the menu bar");
        assert!(top(layout.frame) > top(screen.visible) - 20.0);
    }
}

#[test]
fn takes_no_room_while_the_engine_is_idle() {
    let screen = macbook();
    let idle = NotchLayout::new(&screen, false, false).unwrap();
    assert_eq!(idle.frame, screen.notch().unwrap(), "it covers part of the menu bar");
    // The pointer still opens it there.
    assert!(NotchLayout::new(&screen, true, false).unwrap().frame.h > 100.0);
    assert_eq!(NotchLayout::new(&external(), false, false), None, "a pill with nothing to say");
}

#[test]
fn the_buttons_are_inside_the_expanded_body() {
    for screen in [macbook(), external()] {
        let layout = NotchLayout::new(&screen, true, true).unwrap();
        let [open, copy, load] = layout.buttons();
        assert!(open.right() < copy.x && copy.right() < load.x);
        assert!(layout.reason().bottom() <= open.y, "the reason of a failure covers the buttons");
        for button in [open, copy, load] {
            assert!(button.y > layout.header && button.x > 0.0);
            assert!(button.right() < layout.frame.w && button.bottom() < layout.frame.h);
        }
    }
}

#[test]
fn follows_display_changes() {
    let mut panel = NotchPanel::default();
    assert_eq!(panel.layout(true), None, "no display, no panel");
    panel.set_screens(vec![external()]);
    assert_eq!(panel.layout(true), NotchLayout::new(&external(), false, true));
    // The display with the notch wins, even if it is not the main one.
    panel.set_screens(vec![external(), macbook()]);
    assert_eq!(panel.layout(true), NotchLayout::new(&macbook(), false, true));
    let mut scaled = macbook();
    scaled.frame.w = 1800.0;
    scaled.left.w = 807.0;
    scaled.right = Rect::new(993.0, 950.0, 807.0, 32.0);
    panel.set_screens(vec![scaled]);
    assert_eq!(panel.layout(true).unwrap().frame.mid_x(), 900.0);
}
