mod support;

use inferrax_app::app::{Action, Request, Tab};
use inferrax_app::cg::Bitmap;
use inferrax_app::engine::EngineState;
use inferrax_app::geometry::Rect;
use inferrax_app::glance::{Glance, Phase};
use inferrax_app::library::HUB_MODELS;
use inferrax_app::notch::{Screen, draw};
use inferrax_app::window;
use support::*;

const MAC_MEMORY: u64 = 64 << 30;

fn glance(rig: &Rig) -> Glance {
    let engine = rig.engine();
    Glance::new(&engine, rig.app.progress(&engine).as_ref(), MAC_MEMORY)
}

fn assert_no_values(rig: &Rig) {
    let glance = glance(rig);
    assert_eq!((glance.badge.as_str(), glance.fill), ("", None));
    assert!(!glance.spoken().contains("tokens per second"), "{}", glance.spoken());
    assert!(!glance.spoken().contains("GB"), "{}", glance.spoken());
}

#[test]
fn shows_the_engine_and_unloads_it() {
    let mut rig = Rig::on_free_port();
    assert_eq!(glance(&rig).phase, Phase::Idle);
    assert_eq!(glance(&rig).model, "No model is running");

    rig.click("load");
    rig.wait_for(EngineState::Running);
    wait_until("a rate", || glance(&rig).short == "0 tok/s");
    let running = glance(&rig);
    assert_eq!((running.phase, running.model.as_str()), (Phase::Running, "My Model"));
    assert_eq!((running.label.as_str(), running.status.as_str()), ("Answering", "2 requests"));
    assert_eq!((running.value.as_str(), running.unit.as_str()), ("0.0", "tokens per second"));
    assert_eq!((running.note.as_str(), running.fill), ("12.5 of 64 GB", Some(12.5 / 64.0)));
    assert_eq!(running.beside(), "0.0 tok/s");
    assert_eq!(running.spoken(), "Answering, My Model, 0.0 tokens per second, 12.5 of 64 GB");

    window::handle(&mut rig.app, "notch.unload", "", 0);
    assert_no_values(&rig);
    rig.wait_for(EngineState::Stopped);
    assert_no_values(&rig);
}

#[test]
fn a_failure_shows_its_reason_and_no_old_values() {
    let mut rig = Rig::on_free_port();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    wait_until("a rate", || !glance(&rig).badge.is_empty());
    unsafe { libc::kill(rig.engine().pid.unwrap() as i32, libc::SIGKILL) };
    rig.wait_for(EngineState::Failed);
    let failed = glance(&rig);
    assert_eq!((failed.phase, failed.short.as_str()), (Phase::Failed, "Problem"));
    assert!(failed.value.contains("ran out of memory"), "{}", failed.value);
    assert_no_values(&rig);
}

#[test]
fn opening_it_leads_to_the_running_model() {
    let mut rig = Rig::on_free_port();
    let model = rig.selected();
    rig.click("load");
    rig.wait_for(EngineState::Running);
    rig.select(HUB_MODELS[0]);
    rig.show(Tab::Log);
    // The panel and the Dynamic Island send different names for the same.
    for id in ["notch.open", "open_active"] {
        assert_eq!(window::handle(&mut rig.app, id, "", 0), Some(Request::ShowWindow));
        assert_eq!((rig.selected(), rig.app.tab()), (model.clone(), Tab::Activity));
    }
}

#[test]
fn hover_or_click_expands_it() {
    let mut rig = Rig::new();
    assert!(!rig.app.notch.expanded());
    rig.app.perform(Action::NotchHover(true));
    assert!(rig.app.notch.expanded());
    rig.app.perform(Action::NotchHover(false));
    assert!(!rig.app.notch.expanded());
    rig.app.perform(Action::NotchClick);
    assert!(rig.app.notch.expanded(), "a click works without hovering");
    rig.app.perform(Action::NotchHover(true));
    rig.app.perform(Action::NotchHover(false));
    assert!(rig.app.notch.expanded(), "a click keeps it open");
    rig.app.perform(Action::NotchClick);
    assert!(!rig.app.notch.expanded());
}

#[test]
fn the_setting_is_on_by_default_and_remembered() {
    let mut rig = Rig::new();
    assert_eq!(rig.control("show_notch").selected, 1);
    window::handle(&mut rig.app, "show_notch", "", 0);
    assert_eq!(rig.control("show_notch").selected, 0);
    let Rig { app, dir } = rig;
    drop(app);
    assert!(!Rig::open(&dir).settings().show_notch);
}

#[test]
fn both_sizes_can_be_drawn() {
    let mut rig = Rig::on_free_port();
    rig.app.notch.set_screens(vec![Screen {
        frame: Rect::new(0.0, 0.0, 1920.0, 1080.0),
        visible: Rect::new(0.0, 0.0, 1920.0, 1055.0),
        ..Screen::default()
    }]);
    let count = |rig: &Rig, wanted: fn(&[u8; 4]) -> bool| {
        let layout = rig.app.notch.layout(true).unwrap();
        let bitmap = Bitmap::new(layout.frame.w as usize, layout.frame.h as usize).unwrap();
        draw(&bitmap.canvas(), &layout, &glance(rig), rig.app.notch.expanded(), 0);
        let pixels = bitmap.pixels();
        assert_eq!(pixels[0][3], 0, "the corners are transparent");
        pixels.iter().filter(|p| p[3] == 255 && wanted(p)).count()
    };
    let bright = |rig: &Rig| count(rig, |p| p[1] > 100);
    // The cyan of the lit strokes.
    let lit = |rig: &Rig| count(rig, |p| p[0] < 60 && p[1] > 190 && p[2] > 210);
    assert_eq!(bright(&rig), 0, "idle and closed, there is nothing to say");
    rig.app.perform(Action::NotchClick);
    assert!(bright(&rig) > 20, "no visible text or marker");
    assert_eq!(lit(&rig), 0, "nothing uses memory");
    rig.click("load");
    rig.wait_for(EngineState::Running);
    wait_until("values", || rig.engine().telemetry.samples().len() >= 2);
    assert!(bright(&rig) > 20, "no values");
    assert!(lit(&rig) > 100, "the memory meter is empty");
    rig.app.perform(Action::NotchClick);
    assert!(bright(&rig) > 20, "no visible speed");
}
