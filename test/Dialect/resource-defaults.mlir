// RUN: ent-opt %s -split-input-file -verify-diagnostics

ent.resource @Sound (volume: f32, off: i1) {ent.defaults = [1.0 : f32, unit]}

// -----

// expected-error @+1 {{'ent.defaults' says a value, or unit, for each field}}
ent.resource @Sound (volume: f32, off: i1) {ent.defaults = [1.0 : f32]}

// -----

// expected-error @+1 {{field "volume" of type 'f32' cannot start as 1 : i32}}
ent.resource @Sound (volume: f32) {ent.defaults = [1 : i32]}
