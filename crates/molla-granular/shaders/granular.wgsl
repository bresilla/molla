// MLS-MPM granular solver on a block-sparse grid: block activation, P2G,
// grid update with frictional colliders, G2P with Mohr-Coulomb or Drucker-Prager
// return mapping, and particle reordering. Grid nodes live in 4x4x4 blocks whose
// slots come from an open-addressing hash of the block key, rebuilt every
// substep from the particle stencils.
// The prelude (prepended by the host) defines `GridAtom`, `grid_add`,
// `grid_get`, `grid_zero` and `wrench_add` for native or emulated float atomics.

const WG: u32 = 128u;

struct Params {
    origin: vec3<f32>,
    dx: f32,
    dims: vec3<u32>,
    count: u32,
    gravity: vec3<f32>,
    dt: f32,
    domain_min: vec3<f32>,
    inv_dx: f32,
    domain_max: vec3<f32>,
    wall_friction: f32,
    particle_volume: f32,
    time: f32,
    colliders: u32,
    sort_len: u32,
    table_mask: u32,
    floor_friction: f32,
    bodies: u32,
    capacity: u32,
    // bit 2 * axis + side marks a mirror face, side 0 at domain_min
    mirror: u32,
    // 1 to carry along what the places round away
    exact: u32,
    pad1: u32,
    pad2: u32,
}

struct Material {
    // mu, lambda, density, friction angle in degrees
    elastic: vec4<f32>,
    // hardening h0, h1, h2, h3 in degrees; h0 < 0 disables hardening
    hardening: vec4<f32>,
    // cohesion, tensile strength (Pa), 1 for the Drucker-Prager cone else Mohr-Coulomb, one over the
    // plastic strain at which both strengths are gone
    cohesion: vec4<f32>,
    // spread of ln cohesion, of the friction angle and of the density, unused
    spread: vec4<f32>,
    // one over the normal stress from which shear no longer tears soil; density below which soil
    // without cohesion left carries nothing, or 0; largest opening it remembers otherwise
    tear: vec4<f32>,
}

struct Collider {
    position_kind: vec4<f32>,
    rotation: vec4<f32>,
    linear_friction: vec4<f32>,
    angular: vec4<f32>,
    dims: vec4<f32>,
}


// rigid body integrated on the GPU after every grid update; its collider
// follows at index colliders - bodies + i
struct Body {
    // 1 / mass, then 1 on free linear axes
    inv_mass: vec4<f32>,
    // principal moments, then 1 when the domain faces do not hold the body
    inertia: vec4<f32>,
    free_angular: vec4<f32>,
    force: vec4<f32>,
    torque: vec4<f32>,
    // wrench accumulator values already applied this step
    seen_linear: vec4<f32>,
    seen_angular: vec4<f32>,
}
struct SdfHead {
    origin_cell: vec4<f32>,
    dims_offset: vec4<u32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> materials: array<Material>;
@group(0) @binding(2) var<storage, read_write> colliders: array<Collider>;
@group(0) @binding(3) var<storage, read> sdf_heads: array<SdfHead>;
@group(0) @binding(4) var<storage, read> sdf_values: array<f32>;
@group(0) @binding(5) var<storage, read_write> bodies: array<Body>;
// ground at rest: node x and z of its first column, columns along x and z,
// columns along a tile, tiles along x and z, how far a grain may move from its
// place, seconds since the last look per cell, the same in 63rds of a swing; then
// the solid height
// of every column, then a mark per tile: 1 grains, 2 leaving, 0 at rest
@group(0) @binding(6) var<storage, read> ground: array<u32>;
// per tile: grains, those that have left their place, whether one has by side -x,
// +x, -z, +z, way of the others along x, y, z, then for every block of the tile
// number and way of those of
// the others in its two topmost cells; after the tiles grains outside them,
// leaving grains and frozen grains; then the highest grain of every column
@group(0) @binding(7) var<storage, read_write> tiles: array<atomic<u32>>;

@group(1) @binding(0) var<storage, read_write> px: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> pv: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> pc: array<mat3x3<f32>>;
@group(1) @binding(3) var<storage, read_write> pf: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> ps: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> pid: array<u32>;

@group(2) @binding(0) var<storage, read_write> grid: array<GridAtom>;
@group(2) @binding(1) var<storage, read_write> gv: array<vec4<f32>>;
@group(2) @binding(2) var<storage, read_write> wrench: array<GridAtom>;
// table: (key + 1, slot) pairs, 0 key = empty; counters: active blocks,
// peak blocks, overflow flag, grains whose state is no number in each substep, grains whose state
// stopped being one, place of the first of them; args: indirect dispatch of the grid update
@group(2) @binding(3) var<storage, read_write> table: array<atomic<u32>>;
@group(2) @binding(4) var<storage, read_write> block_keys: array<u32>;
@group(2) @binding(5) var<storage, read_write> counters: array<atomic<u32>>;
@group(2) @binding(6) var<storage, read_write> args: array<u32>;
// links: slots of the 2x2x2 blocks at and above each active block
@group(2) @binding(7) var<storage, read_write> links: array<u32>;

@group(3) @binding(0) var<storage, read_write> keys: array<u32>;
@group(3) @binding(1) var<storage, read_write> ids: array<u32>;
// the affine matrix with the free word behind every column
@group(1) @binding(2) var<storage, read_write> pc_words: array<vec4<f32>>;

// The w of the second stress row holds the material plus 256 times the variation code of the grain.
fn material_of(word: f32) -> Material {
    return materials[u32(word) & 0xffu];
}

// Standard deviates of a variation code, two bytes with 128 for zero; code 0 is no variation.
fn deviates(word: f32) -> vec2<f32> {
    let code = u32(word) >> 8u;
    if code == 0u { return vec2<f32>(0.0); }
    return (vec2<f32>(f32(code & 0xffu), f32(code >> 8u)) - 128.0) * (3.0 / 127.0);
}

// Shares of its material's that a grain has of the strengths, the friction angle and the density.
fn natural(mat: Material, word: f32) -> vec3<f32> {
    let z = deviates(word);
    let spread = mat.spread.x;
    let hold = exp(spread * z.x - 0.5 * spread * spread);
    return vec3<f32>(hold, 1.0 + mat.spread.y * z.y, 1.0 + mat.spread.z * z.y);
}

fn thread_index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * WG;
}

// ---- sparse block table -----------------------------------------------------

const NO_SLOT: u32 = 0xffffffffu;

fn block_dims() -> vec3<u32> {
    return (P.dims + 3u) / 4u;
}

fn block_key(blk: vec3<i32>) -> u32 {
    let nb = block_dims();
    let b = vec3<u32>(blk);
    return b.x + nb.x * (b.y + nb.y * b.z);
}

fn block_inside(blk: vec3<i32>) -> bool {
    return all(blk >= vec3<i32>(0)) && all(vec3<u32>(blk) < block_dims());
}

fn table_start(key: u32) -> u32 {
    var h = key;
    h ^= h >> 16u;
    h *= 0x85ebca6bu;
    h ^= h >> 13u;
    h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h & P.table_mask;
}

fn insert_block(blk: vec3<i32>) {
    if !block_inside(blk) { return; }
    let tag = block_key(blk) + 1u;
    var h = table_start(tag - 1u);
    var probes = 0u;
    loop {
        if probes > P.table_mask {
            atomicStore(&counters[2], 1u);
            return;
        }
        let r = atomicCompareExchangeWeak(&table[2u * h], 0u, tag);
        if r.exchanged || r.old_value == tag { return; }
        if r.old_value != 0u {
            h = (h + 1u) & P.table_mask;
            probes += 1u;
        }
    }
}

fn slot_of(blk: vec3<i32>) -> u32 {
    if !block_inside(blk) { return NO_SLOT; }
    let tag = block_key(blk) + 1u;
    var h = table_start(tag - 1u);
    for (var probe = 0u; probe <= P.table_mask; probe++) {
        let k = atomicLoad(&table[2u * h]);
        if k == tag { return atomicLoad(&table[2u * h + 1u]); }
        if k == 0u { return NO_SLOT; }
        h = (h + 1u) & P.table_mask;
    }
    return NO_SLOT;
}

fn node_slot(slot: u32, node: vec3<i32>) -> u32 {
    let l = vec3<u32>(node & vec3<i32>(3));
    return slot * 64u + l.x + 4u * l.y + 16u * l.z;
}

fn stencil_base(p: u32) -> vec3<i32> {
    return vec3<i32>(floor((px[p].xyz - P.origin) * P.inv_dx - 0.5));
}

// slots of the up to 2x2x2 blocks under the 3x3x3 stencil at `base`
fn stencil_slots(base: vec3<i32>) -> array<u32, 8> {
    let lo = base / 4;
    let span = (base + 2) / 4 - lo;
    let own = slot_of(lo);
    var s: array<u32, 8>;
    for (var q = 0u; q < 8u; q++) {
        let o = vec3<i32>(vec3<u32>(q & 1u, (q >> 1u) & 1u, q >> 2u));
        s[q] = NO_SLOT;
        if own != NO_SLOT && all(o <= span) { s[q] = links[8u * own + q]; }
    }
    return s;
}

fn stencil_node(slots: array<u32, 8>, base: vec3<i32>, node: vec3<i32>) -> u32 {
    let o = node / 4 - base / 4;
    let slot = slots[o.x + 2 * o.y + 4 * o.z];
    if slot == NO_SLOT { return NO_SLOT; }
    return node_slot(slot, node);
}

@compute @workgroup_size(WG)
fn mark_blocks(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.count { return; }
    let base = stencil_base(p);
    let lo = base / 4;
    let span = (base + 2) / 4 - lo;
    if p > 0u {
        let prev = stencil_base(p - 1u);
        if all(prev / 4 == lo) && all((prev + 2) / 4 - prev / 4 == span) { return; }
    }
    for (var q = 0; q < 8; q++) {
        let o = vec3<i32>(q & 1, (q >> 1) & 1, q >> 2);
        if all(o <= span) { insert_block(lo + o); }
    }
}

@compute @workgroup_size(WG)
fn assign_slots(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let h = thread_index(gid, nwg);
    if h > P.table_mask { return; }
    let tag = atomicLoad(&table[2u * h]);
    if tag == 0u { return; }
    let s = atomicAdd(&counters[0], 1u);
    if s < P.capacity {
        atomicStore(&table[2u * h + 1u], s);
        block_keys[s] = tag - 1u;
    } else {
        atomicStore(&table[2u * h + 1u], NO_SLOT);
        atomicStore(&counters[2], 1u);
    }
}

@compute @workgroup_size(1)
fn grid_args() {
    let live = atomicLoad(&counters[0]);
    atomicMax(&counters[1], live);
    let n = min(live, P.capacity);
    let x = min(n, 65535u);
    args[0] = x;
    args[1] = select(0u, (n + x - 1u) / x, x > 0u);
    args[2] = 1u;
}

@compute @workgroup_size(WG)
fn link_blocks(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = thread_index(gid, nwg);
    let s = t / 8u;
    if s >= min(atomicLoad(&counters[0]), P.capacity) { return; }
    let key = block_keys[s];
    let nb = block_dims();
    let b = vec3<u32>(key % nb.x, (key / nb.x) % nb.y, key / (nb.x * nb.y));
    let q = t % 8u;
    let o = vec3<u32>(q & 1u, (q >> 1u) & 1u, q >> 2u);
    links[t] = slot_of(vec3<i32>(b + o));
}

// whether a part is infinite or no number, told from the bits because comparisons may be left out
fn broken(v: vec3<f32>) -> bool {
    return any((bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u)) == vec3<u32>(0x7f800000u));
}

fn bspline(fx: vec3<f32>) -> array<vec3<f32>, 3> {
    let a = 1.5 - fx;
    let b = fx - 1.0;
    let c = fx - 0.5;
    return array<vec3<f32>, 3>(0.5 * a * a, 0.75 - b * b, 0.5 * c * c);
}

fn symmetric(s0: vec4<f32>, s1: vec4<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(s0.x, s1.x, s1.y),
        vec3<f32>(s1.x, s0.y, s1.z),
        vec3<f32>(s1.y, s1.z, s0.z),
    );
}

// ---- particle to grid ------------------------------------------------------

// Particles arrive sorted by 4x4x4 cell block. Each workgroup accumulates the
// particles of its first and last block in two 7x7x7 node tiles of fixed-point
// shared memory, scaled by the largest contribution bound in the workgroup, and
// flushes the tiles with one global atomic per touched node and channel.
// Particles of any other block go straight to global atomics.

const TILE: i32 = 7;
const TILE_NODES: u32 = 343u;
const TILE_SLOTS: u32 = 2744u;
const FIXED_RANGE: f32 = 1073741824.0;

var<workgroup> wg_acc: array<atomic<i32>, TILE_SLOTS>;
var<workgroup> wg_bound: array<atomic<u32>, 4>;
var<workgroup> wg_corner: array<vec3<i32>, 2>;
var<workgroup> wg_slots: array<u32, 54>;

@compute @workgroup_size(WG)
fn p2g(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let first = (wid.x + wid.y * nwg.x) * WG;
    if first >= P.count { return; }
    let p = first + li;
    let live = p < P.count;
    for (var s = li; s < TILE_SLOTS; s += WG) { atomicStore(&wg_acc[s], 0); }
    if li < 4u { atomicStore(&wg_bound[li], 0u); }

    var xp = vec3<f32>(3.0);
    var mass = 0.0;
    var momentum = vec3<f32>(0.0);
    var affine = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    if live {
        let s1 = ps[2u * p + 1u];
        let mat = material_of(s1.w);
        mass = mat.elastic.z * P.particle_volume;
        if s1.w >= 256.0 { mass *= natural(mat, s1.w).z; }
        xp = (px[p].xyz - P.origin) * P.inv_dx;
        let tau = symmetric(ps[2u * p], s1);
        affine = tau * (-P.dt * P.particle_volume * 4.0 * P.inv_dx * P.inv_dx) + pc[p] * mass;
        momentum = pv[p].xyz * mass;
    }
    let corner = (vec3<i32>(floor(xp)) / 4) * 4 - vec3<i32>(1);
    let last = min(WG, P.count - first) - 1u;
    if li == 0u { wg_corner[0] = corner; }
    if li == last { wg_corner[1] = corner; }
    if live {
        let rows = transpose(affine);
        let reach = 2.6 * P.dx;
        atomicMax(&wg_bound[0], bitcast<u32>(abs(momentum.x) + length(rows[0]) * reach));
        atomicMax(&wg_bound[1], bitcast<u32>(abs(momentum.y) + length(rows[1]) * reach));
        atomicMax(&wg_bound[2], bitcast<u32>(abs(momentum.z) + length(rows[2]) * reach));
        atomicMax(&wg_bound[3], bitcast<u32>(mass));
    }
    workgroupBarrier();
    let c0 = wg_corner[0];
    let c1 = wg_corner[1];
    var scale = vec4<f32>(0.0);
    for (var c = 0u; c < 4u; c++) {
        let bound = bitcast<f32>(atomicLoad(&wg_bound[c]));
        if bound > 0.0 { scale[c] = FIXED_RANGE / (f32(WG) * bound); }
    }
    let tiles = select(2u, 1u, all(c0 == c1));
    if li < tiles * 27u {
        let o = i32(li % 27u);
        let blk = (select(c1, c0, li < 27u) + 1) / 4 - 1 + vec3<i32>(o % 3, (o / 3) % 3, o / 9);
        wg_slots[li] = slot_of(blk);
    }

    if live {
        var tile = 2u;
        var origin = c0;
        if all(corner == c0) {
            tile = 0u;
        } else if all(corner == c1) {
            tile = 1u;
            origin = c1;
        }
        let base = floor(xp - 0.5);
        let fx = xp - base;
        var w = bspline(fx);
        let b = vec3<i32>(base);
        var slots: array<u32, 8>;
        if tile == 2u { slots = stencil_slots(b); }
        for (var i = 0; i < 3; i++) {
            for (var j = 0; j < 3; j++) {
                for (var k = 0; k < 3; k++) {
                    let weight = w[i].x * w[j].y * w[k].z;
                    let dpos = (vec3<f32>(f32(i), f32(j), f32(k)) - fx) * P.dx;
                    let m = vec4<f32>(weight * (momentum + affine * dpos), weight * mass);
                    let node = b + vec3<i32>(i, j, k);
                    if tile < 2u {
                        let l = node - origin;
                        let slot = 4u * (tile * TILE_NODES + u32(l.x + TILE * (l.y + TILE * l.z)));
                        for (var c = 0u; c < 4u; c++) {
                            atomicAdd(&wg_acc[slot + c], i32(round(m[c] * scale[c])));
                        }
                    } else {
                        let n = stencil_node(slots, b, node);
                        if n != NO_SLOT {
                            grid_add(4u * n, m.x);
                            grid_add(4u * n + 1u, m.y);
                            grid_add(4u * n + 2u, m.z);
                            grid_add(4u * n + 3u, m.w);
                        }
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let dims = vec3<i32>(P.dims);
    for (var s = li; s < tiles * TILE_NODES; s += WG) {
        let t = s / TILE_NODES;
        let local = i32(s % TILE_NODES);
        let l = vec3<i32>(local % TILE, (local / TILE) % TILE, local / (TILE * TILE));
        let node = select(c1, c0, t == 0u) + l;
        if any(node < vec3<i32>(0)) || any(node >= dims) { continue; }
        let bl = (l + 3) / 4;
        let slot = wg_slots[t * 27u + u32(bl.x + 3 * (bl.y + 3 * bl.z))];
        if slot == NO_SLOT { continue; }
        let n = 4u * node_slot(slot, node);
        for (var c = 0u; c < 4u; c++) {
            let v = atomicLoad(&wg_acc[4u * s + c]);
            if v != 0 { grid_add(n + c, f32(v) / scale[c]); }
        }
    }
}

// ---- ground at rest --------------------------------------------------------

const GROUND_HEAD: u32 = 11u;
// words of a tile ahead of its blocks, and cells along the side of a block
const TILE_HEAD: u32 = 18u;
// pressure of one count, and the most that one grain counts, Pa
const PRESS_UNIT: f32 = 4.0;
const MOST_PRESS: f32 = 2e5;
const BLOCK: u32 = 2u;
const TOTALS: u32 = 3u;
// first wrench word behind the 64 colliders
const HELD_WRENCH: u32 = 512u;
const LEAVING: u32 = 2u;

fn ground_word(i: u32) -> i32 {
    return bitcast<i32>(ground[i]);
}

fn ground_top(c: vec2<i32>) -> f32 {
    let size = vec2<i32>(ground_word(2u), ground_word(3u));
    if any(c < vec2<i32>(0)) || any(c >= size) { return -1e30; }
    return bitcast<f32>(ground[GROUND_HEAD + u32(c.y * size.x + c.x)]);
}

// whether the node over grid column `node` at height `y` lies on or in one of
// the four solid columns around it
fn ground_holds(node: vec2<i32>, y: f32) -> bool {
    if ground[2] == 0u { return false; }
    let c = node - vec2<i32>(ground_word(0u), ground_word(1u));
    let top = max(
        max(ground_top(c), ground_top(c - vec2<i32>(1, 0))),
        max(ground_top(c - vec2<i32>(0, 1)), ground_top(c - vec2<i32>(1, 1))),
    );
    return y <= top + 1e-4 * P.dx;
}

// a frozen grain weighs and presses on the grid but does not move; its plastic
// strain is stored negative
fn is_frozen(p: u32) -> bool {
    return ps[2u * p].w < 0.0;
}

// place of a grain in cells from the corner of the first tile
fn ground_place(p: u32) -> vec2<f32> {
    let x = (px[p].xyz - P.origin) * P.inv_dx;
    return x.xz - vec2<f32>(f32(ground_word(0u)), f32(ground_word(1u)));
}

fn tile_count() -> vec2<i32> {
    return vec2<i32>(ground_word(5u), ground_word(6u));
}

fn blocks_along() -> u32 {
    return (ground[4] + BLOCK - 1u) / BLOCK;
}

fn tile_words() -> u32 {
    let n = blocks_along();
    return TILE_HEAD + 4u * n * n;
}

fn tile_mark(t: vec2<i32>) -> u32 {
    let n = tile_count();
    if any(t < vec2<i32>(0)) || any(t >= n) { return 0u; }
    return ground[GROUND_HEAD + ground[2] * ground[3] + u32(t.y * n.x + t.x)];
}

// tile a grain at `place` belongs to: the one it lies in, or one made of grains
// when it is no more than half a cell past that tile's side
fn owner_tile(place: vec2<f32>) -> vec2<i32> {
    let n = f32(ground[4]);
    let home = vec2<i32>(floor(place / n));
    if tile_mark(home) != 0u { return home; }
    var steps = array<vec2<f32>, 8>(
        vec2<f32>(-0.5, 0.0), vec2<f32>(0.5, 0.0), vec2<f32>(0.0, -0.5), vec2<f32>(0.0, 0.5),
        vec2<f32>(-0.5, -0.5), vec2<f32>(0.5, -0.5), vec2<f32>(-0.5, 0.5), vec2<f32>(0.5, 0.5),
    );
    for (var i = 0; i < 8; i++) {
        let t = vec2<i32>(floor((place + steps[i]) / n));
        if tile_mark(t) != 0u { return t; }
    }
    return home;
}

// where a grain lies within its cell, 8 bits an axis, and for how long it has been
// away from there, 6 bits, as the bits of a finite number; kept in the free word
// behind the third column of its affine matrix
fn place_mark(place: vec3<u32>, away: u32) -> f32 {
    let v = place.x | (place.y << 8u) | (place.z << 16u) | (away << 24u);
    return bitcast<f32>((v & 0x1fffffffu) | 0x20000000u | ((v >> 29u) << 31u));
}

// whether a grain is no higher than two cells over the solid ground of a column
fn touches(p: u32, column: vec2<i32>) -> bool {
    return px[p].y <= ground_top(column) + 2.0 * P.dx;
}

// where the highest grain of the column at `place` is kept
fn column_word(place: vec2<f32>) -> u32 {
    let n = tile_count();
    let c = vec2<i32>(floor(place));
    let wide = n.x * i32(ground[4]);
    return tile_words() * u32(n.x * n.y) + TOTALS + u32(c.y * wide + c.x);
}

fn in_window(place: vec2<f32>) -> bool {
    let size = vec2<f32>(tile_count()) * f32(ground[4]);
    return all(place >= vec2<f32>(0.0)) && all(place < size);
}

@compute @workgroup_size(WG)
fn column_tops(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.count || is_frozen(p) { return; }
    let place = ground_place(p);
    if !in_window(place) { return; }
    let high = (px[p].y - P.origin.y) * P.inv_dx;
    atomicMax(&tiles[column_word(place)], u32(max(high, 0.0) * 256.0) + 1u);
}

fn add_press(at: u32, out: i32, down: i32) {
    atomicAdd(&tiles[at], bitcast<u32>(out));
    atomicAdd(&tiles[at + 1u], bitcast<u32>(down));
}

@compute @workgroup_size(WG)
fn tile_activity(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.count || is_frozen(p) { return; }
    let n = tile_count();
    let place = ground_place(p);
    let t = owner_tile(place);
    if any(t < vec2<i32>(0)) || any(t >= n) {
        atomicAdd(&tiles[tile_words() * u32(n.x * n.y)], 1u);
        return;
    }
    var o = tile_words() * u32(t.y * n.x + t.x);
    let side = f32(ground[4]);
    let local = place - vec2<f32>(t) * side;
    let within = fract((px[p].xyz - P.origin) * P.inv_dx);
    let word = bitcast<u32>(pc_words[3u * p + 2u].w);
    let marked = (word & 0x20000000u) != 0u;
    let v = (word & 0x1fffffffu) | ((word >> 31u) << 29u);
    let mark = vec3<u32>(v, v >> 8u, v >> 16u) & vec3<u32>(255u);
    let d = within - (vec3<f32>(mark) + 0.5) / 256.0;
    let way = length(d - round(d));
    // away for longer than a swing, or so fast that it may have crossed half a cell
    let away = select(0u, (v >> 24u) + (ground[9] & 63u), way > bitcast<f32>(ground[7]));
    let fast = max(way, length(pv[p].xyz) * bitcast<f32>(ground[8])) > 0.4;
    let gone = !marked || fast || away >= 63u;
    // every grain gets a new place now and then, so that slow creep never adds up
    if gone || (ground[9] & 64u) != 0u {
        pc_words[3u * p + 2u].w = place_mark(vec3<u32>(within * 256.0) & vec3<u32>(255u), 0u);
    } else {
        pc_words[3u * p + 2u].w = place_mark(mark, away);
    }
    // in the air over ground at rest it wakes nothing, but where it lands within
    // two looks or two cells the ground wakes now; one look would only see the
    // underside of a clod, and too small a blow
    let high = (px[p].y - ground_top(vec2<i32>(floor(place)))) * P.inv_dx;
    if tile_mark(t) == 0u && high > 2.0 {
        // time in which it stops, over the cell size
        let stop = max(bitcast<f32>(ground[8]), 1.0 / max(length(pv[p].xyz), 1e-6));
        let step = pv[p].xyz * 2.0 * stop;
        let ahead = place + step.xz;
        let under = ground_top(vec2<i32>(floor(ahead)));
        if (px[p].y - under) * P.inv_dx + step.y > 2.0 { return; }
        let landing = vec2<i32>(floor(ahead / side));
        if any(landing < vec2<i32>(0)) || any(landing >= n) || tile_mark(landing) != 0u { return; }
        o = tile_words() * u32(landing.y * n.x + landing.x);
        atomicAdd(&tiles[o], 1u);
        atomicAdd(&tiles[o + 1u], u32(max(-pv[p].y, 0.0) / stop * P.inv_dx));
        return;
    }
    atomicAdd(&tiles[o], 1u);
    let press = vec3<i32>(round(clamp(-ps[2u * p].xyz, vec3<f32>(-MOST_PRESS), vec3<f32>(MOST_PRESS)) / PRESS_UNIT));
    if length(pv[p].xyz) > bitcast<f32>(ground[10]) { atomicAdd(&tiles[o + 17u], 1u); }
    if local.x < 2.0 { add_press(o + 9u, press.x, press.y); }
    if local.x > side - 2.0 { add_press(o + 11u, press.x, press.y); }
    if local.y < 2.0 { add_press(o + 13u, press.z, press.y); }
    if local.y > side - 2.0 { add_press(o + 15u, press.z, press.y); }
    if !gone {
        // way of the tile as a whole, signed
        let sum = vec3<i32>(round((d - round(d)) * 65536.0));
        atomicAdd(&tiles[o + 6u], bitcast<u32>(sum.x));
        atomicAdd(&tiles[o + 7u], bitcast<u32>(sum.y));
        atomicAdd(&tiles[o + 8u], bitcast<u32>(sum.z));
        if !in_window(place) { return; }
        // a thin layer that creeps is lost in the mean of the whole tile
        let top = f32(atomicLoad(&tiles[column_word(place)])) / 256.0;
        if top - (px[p].y - P.origin.y) * P.inv_dx > 2.0 { return; }
        let many = blocks_along();
        let at = min(vec2<u32>(max(local, vec2<f32>(0.0))) / BLOCK, vec2<u32>(many - 1u));
        let b = o + TILE_HEAD + 4u * (at.y * many + at.x);
        atomicAdd(&tiles[b], 1u);
        atomicAdd(&tiles[b + 1u], bitcast<u32>(sum.x));
        atomicAdd(&tiles[b + 2u], bitcast<u32>(sum.y));
        atomicAdd(&tiles[b + 3u], bitcast<u32>(sum.z));
        return;
    }
    atomicAdd(&tiles[o + 1u], 1u);
    if !marked { return; }
    // one that is higher over the ground beyond the side does not touch it
    let c = vec2<i32>(floor(place));
    let first = t * i32(ground[4]);
    let beyond = first + vec2<i32>(i32(ground[4]));
    if local.x < 2.0 && touches(p, vec2<i32>(first.x - 1, c.y)) { atomicMax(&tiles[o + 2u], 1u); }
    if local.x > side - 2.0 && touches(p, vec2<i32>(beyond.x, c.y)) { atomicMax(&tiles[o + 3u], 1u); }
    if local.y < 2.0 && touches(p, vec2<i32>(c.x, first.y - 1)) { atomicMax(&tiles[o + 4u], 1u); }
    if local.y > side - 2.0 && touches(p, vec2<i32>(c.x, beyond.y)) { atomicMax(&tiles[o + 5u], 1u); }
}

// ---- grid update -----------------------------------------------------------

fn friction_project(v: vec3<f32>, n: vec3<f32>, mu: f32) -> vec3<f32> {
    let vn = dot(v, n);
    if vn >= 0.0 { return v; }
    let vt = v - vn * n;
    let lt = length(vt);
    if lt <= -mu * vn { return vec3<f32>(0.0); }
    return vt * (1.0 + mu * vn / lt);
}

fn face_mirror(a: u32, side: u32) -> bool {
    return (P.mirror & (1u << (2u * a + side))) != 0u;
}

fn face_friction(a: u32, side: u32) -> f32 {
    if face_mirror(a, side) { return 0.0; }
    return select(P.wall_friction, P.floor_friction, a == 1u && side == 0u);
}

// Domain face `side` of axis `a` with inward normal `n`: a mirror zeroes the
// normal velocity, a wall projects it with Coulomb friction.
fn face_project(v: vec3<f32>, n: vec3<f32>, a: u32, side: u32) -> vec3<f32> {
    if face_mirror(a, side) { return v - dot(v, n) * n; }
    return friction_project(v, n, face_friction(a, side));
}

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz),
    );
}

fn spin(omega: vec3<f32>, t: f32) -> vec4<f32> {
    let angle = length(omega) * t;
    if angle < 1e-12 { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let axis = normalize(omega);
    return vec4<f32>(axis * sin(0.5 * angle), cos(0.5 * angle));
}

struct Surface {
    distance: f32,
    normal: vec3<f32>,
}

fn any_orthonormal(v: vec3<f32>) -> vec3<f32> {
    let s = select(-1.0, 1.0, v.z >= 0.0);
    let a = -1.0 / (s + v.z);
    let b = v.x * v.y * a;
    return vec3<f32>(b, s + v.y * v.y * a, -v.y);
}

fn sdf_at(h: SdfHead, c: vec3<i32>) -> f32 {
    let n = vec3<i32>(h.dims_offset.xyz);
    let i = vec3<u32>(clamp(c, vec3<i32>(0), n - 1));
    return sdf_values[h.dims_offset.w + i.x + h.dims_offset.x * (i.y + h.dims_offset.y * i.z)];
}

// trilinear sample of grid h at local point p clamped into the grid box
fn sdf_sample(h: SdfHead, p: vec3<f32>) -> f32 {
    let n = vec3<i32>(h.dims_offset.xyz);
    let size = vec3<f32>(n - 1) * h.origin_cell.w;
    let u = clamp(p - h.origin_cell.xyz, vec3<f32>(0.0), size) / h.origin_cell.w;
    let b = max(min(vec3<i32>(floor(u)), n - 2), vec3<i32>(0));
    let f = u - vec3<f32>(b);
    let x00 = mix(sdf_at(h, b), sdf_at(h, b + vec3<i32>(1, 0, 0)), f.x);
    let x10 = mix(sdf_at(h, b + vec3<i32>(0, 1, 0)), sdf_at(h, b + vec3<i32>(1, 1, 0)), f.x);
    let x01 = mix(sdf_at(h, b + vec3<i32>(0, 0, 1)), sdf_at(h, b + vec3<i32>(1, 0, 1)), f.x);
    let x11 = mix(sdf_at(h, b + vec3<i32>(0, 1, 1)), sdf_at(h, b + vec3<i32>(1, 1, 1)), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

// distance from the trilinear sample, normal from central differences one cell
// apart, computed only on contact; outside the grid box the distance to the box
// is added to the nearest boundary sample
fn sdf_surface(g: u32, p: vec3<f32>) -> Surface {
    let h = sdf_heads[g];
    let c = h.origin_cell.w;
    let size = vec3<f32>(vec3<i32>(h.dims_offset.xyz) - 1) * c;
    let q = p - h.origin_cell.xyz;
    let away = max(q - size, vec3<f32>(0.0)) - max(-q, vec3<f32>(0.0));
    let gap = length(away);
    let value = sdf_sample(h, p);
    var s = Surface(value, vec3<f32>(0.0, 1.0, 0.0));
    if gap > 0.0 {
        s = Surface(max(value, 0.0) + gap, away / gap);
    } else if value <= 0.0 {
        let grad = vec3<f32>(
            sdf_sample(h, p + vec3<f32>(c, 0.0, 0.0)) - sdf_sample(h, p - vec3<f32>(c, 0.0, 0.0)),
            sdf_sample(h, p + vec3<f32>(0.0, c, 0.0)) - sdf_sample(h, p - vec3<f32>(0.0, c, 0.0)),
            sdf_sample(h, p + vec3<f32>(0.0, 0.0, c)) - sdf_sample(h, p - vec3<f32>(0.0, 0.0, c)),
        );
        let l = length(grad);
        if l > 1e-12 { s.normal = grad / l; }
    }
    return s;
}

fn local_surface(kind: u32, d: vec3<f32>, p: vec3<f32>) -> Surface {
    switch kind {
        case 0u: {
            return Surface(p.y, vec3<f32>(0.0, 1.0, 0.0));
        }
        case 1u: {
            let l = length(p);
            return Surface(l - d.x, select(vec3<f32>(0.0, 1.0, 0.0), p / l, l > 1e-12));
        }
        case 2u: {
            let q = abs(p) - d;
            let o = max(q, vec3<f32>(0.0));
            let ol = length(o);
            if ol > 0.0 { return Surface(ol, o * sign(p) / ol); }
            let sp = select(vec3<f32>(-1.0), vec3<f32>(1.0), p >= vec3<f32>(0.0));
            if q.x >= q.y && q.x >= q.z { return Surface(q.x, vec3<f32>(sp.x, 0.0, 0.0)); }
            if q.y >= q.z { return Surface(q.y, vec3<f32>(0.0, sp.y, 0.0)); }
            return Surface(q.z, vec3<f32>(0.0, 0.0, sp.z));
        }
        case 3u: {
            let e = p - vec3<f32>(0.0, clamp(p.y, -d.y, d.y), 0.0);
            let l = length(e);
            return Surface(l - d.x, select(vec3<f32>(1.0, 0.0, 0.0), e / l, l > 1e-12));
        }
        case 5u: {
            return sdf_surface(u32(d.x + 0.5), p);
        }
        default: {
            let rl = length(p.xz);
            let radial = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(p.x, 0.0, p.z) / rl, rl > 1e-12);
            let axial = vec3<f32>(0.0, select(-1.0, 1.0, p.y >= 0.0), 0.0);
            let dr = rl - d.x;
            let dy = abs(p.y) - d.y;
            if dr > 0.0 && dy > 0.0 {
                let l = sqrt(dr * dr + dy * dy);
                return Surface(l, (radial * dr + axial * dy) / l);
            }
            if dr > dy { return Surface(dr, radial); }
            return Surface(dy, axial);
        }
    }
}

@compute @workgroup_size(64)
fn grid_update(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let s = wid.x + wid.y * nwg.x;
    if s >= min(atomicLoad(&counters[0]), P.capacity) { return; }
    let key = block_keys[s];
    let nb = block_dims();
    let c = vec3<u32>(key % nb.x, (key / nb.x) % nb.y, key / (nb.x * nb.y)) * 4u
        + vec3<u32>(li % 4u, (li / 4u) % 4u, li / 16u);
    let idx = s * 64u + li;
    if any(c >= P.dims) {
        gv[idx] = vec4<f32>(0.0);
        return;
    }
    let mass = grid_get(4u * idx + 3u);
    let mom = vec3<f32>(grid_get(4u * idx), grid_get(4u * idx + 1u), grid_get(4u * idx + 2u));
    if mass != 0.0 || any(mom != vec3<f32>(0.0)) {
        for (var ch = 0u; ch < 4u; ch++) { grid_zero(4u * idx + ch); }
    }
    if mass <= 0.0 {
        gv[idx] = vec4<f32>(0.0);
        return;
    }
    var v = mom / mass + P.dt * P.gravity;
    let x = P.origin + vec3<f32>(c) * P.dx;
    let eps = 1e-4 * P.dx;
    for (var a = 0; a < 3; a++) {
        var n = vec3<f32>(0.0);
        n[a] = 1.0;
        if x[a] <= P.domain_min[a] + eps { v = face_project(v, n, u32(a), 0u); }
        if x[a] >= P.domain_max[a] - eps { v = face_project(v, -n, u32(a), 1u); }
    }
    var free = 1.0;
    for (var i = 0u; i < P.colliders; i++) {
        let col = colliders[i];
        let t = select(P.time, 0.0, col.angular.w > 0.5);
        let center = col.position_kind.xyz + col.linear_friction.xyz * t;
        let q = quat_mul(spin(col.angular.xyz, t), col.rotation);
        let arm = x - center;
        let local = quat_rotate(vec4<f32>(-q.xyz, q.w), arm);
        let s = local_surface(u32(col.position_kind.w + 0.5), col.dims.xyz, local);
        free *= inside(vec3<f32>(s.distance * P.inv_dx)).x;
        if s.distance > 0.0 { continue; }
        let n = quat_rotate(q, s.normal);
        let vb = col.linear_friction.xyz + cross(col.angular.xyz, arm);
        let before = v;
        v = vb + friction_project(v - vb, n, col.linear_friction.w);
        let impulse = mass * (before - v);
        let torque = cross(arm, impulse);
        let o = 8u * i;
        wrench_add(o, impulse.x);
        wrench_add(o + 1u, impulse.y);
        wrench_add(o + 2u, impulse.z);
        wrench_add(o + 4u, torque.x);
        wrench_add(o + 5u, torque.y);
        wrench_add(o + 6u, torque.z);
    }
    if ground_holds(vec2<i32>(c.xz), x.y) {
        let impulse = mass * v;
        wrench_add(HELD_WRENCH, impulse.x);
        wrench_add(HELD_WRENCH + 1u, impulse.y);
        wrench_add(HELD_WRENCH + 2u, impulse.z);
        v = vec3<f32>(0.0);
    }
    // what the soil weighs where no body is; too little of it is left to tell inside one
    gv[idx] = vec4<f32>(v, select(mass / free, -1.0, free < LEAST_FREE));
}

// ---- rigid bodies -----------------------------------------------------------

struct Extent {
    centre: vec3<f32>,
    half: vec3<f32>,
}

// world-axis bounds of a collider shape rotated by `q`, relative to its position
fn shape_extent(kind: u32, d: vec3<f32>, q: vec4<f32>) -> Extent {
    let c0 = abs(quat_rotate(q, vec3<f32>(1.0, 0.0, 0.0)));
    let c1 = quat_rotate(q, vec3<f32>(0.0, 1.0, 0.0));
    let c2 = abs(quat_rotate(q, vec3<f32>(0.0, 0.0, 1.0)));
    switch kind {
        case 1u: { return Extent(vec3<f32>(0.0), vec3<f32>(d.x)); }
        case 2u: { return Extent(vec3<f32>(0.0), c0 * d.x + abs(c1) * d.y + c2 * d.z); }
        case 3u: { return Extent(vec3<f32>(0.0), abs(c1) * d.y + vec3<f32>(d.x)); }
        case 4u: {
            return Extent(vec3<f32>(0.0), abs(c1) * d.y + d.x * sqrt(max(vec3<f32>(1.0) - c1 * c1, vec3<f32>(0.0))));
        }
        default: {
            let h = sdf_heads[u32(d.x + 0.5)];
            let half = 0.5 * vec3<f32>(vec3<i32>(h.dims_offset.xyz) - 1) * h.origin_cell.w;
            return Extent(quat_rotate(q, h.origin_cell.xyz + half), c0 * half.x + abs(c1) * half.y + c2 * half.z);
        }
    }
}

// apply the medium impulse of this substep, the applied load and gravity on
// free axes, advance the pose with the new twist, and keep free axes inside the
// domain, which is open at the top
@compute @workgroup_size(64)
fn body_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= P.bodies { return; }
    let ci = P.colliders - P.bodies + i;
    var col = colliders[ci];
    var b = bodies[i];
    let o = 8u * ci;
    let total_l = vec3<f32>(wrench_get(o), wrench_get(o + 1u), wrench_get(o + 2u));
    let total_a = vec3<f32>(wrench_get(o + 4u), wrench_get(o + 5u), wrench_get(o + 6u));
    let jl = total_l - b.seen_linear.xyz;
    let ja = total_a - b.seen_angular.xyz;
    b.seen_linear = vec4<f32>(total_l, 0.0);
    b.seen_angular = vec4<f32>(total_a, 0.0);
    let dv = (jl + b.force.xyz * P.dt) * b.inv_mass.x + P.gravity * P.dt;
    var v = col.linear_friction.xyz + dv * b.inv_mass.yzw;
    let q = col.rotation;
    let l = quat_rotate(vec4<f32>(-q.xyz, q.w), ja + b.torque.xyz * P.dt);
    let w = col.angular.xyz + quat_rotate(q, l / b.inertia.xyz) * b.free_angular.xyz;
    var x = col.position_kind.xyz + v * P.dt;
    let kind = u32(col.position_kind.w + 0.5);
    if kind != 0u && b.inertia.w < 0.5 {
        let e = shape_extent(kind, col.dims.xyz, q);
        let free = b.inv_mass.yzw;
        for (var a = 0; a < 3; a++) {
            if free[a] < 0.5 { continue; }
            var n = vec3<f32>(0.0);
            n[a] = 1.0;
            let lo = x[a] + e.centre[a] - e.half[a] - P.domain_min[a];
            let hi = x[a] + e.centre[a] + e.half[a] - P.domain_max[a];
            if lo < 0.0 {
                x[a] -= lo;
                v = mix(v, friction_project(v, n, face_friction(u32(a), 0u)), free);
            } else if hi > 0.0 && (a != 1 || face_mirror(1u, 1u)) {
                x[a] -= hi;
                v = mix(v, friction_project(v, -n, face_friction(u32(a), 1u)), free);
            }
        }
    }
    col.position_kind = vec4<f32>(x, col.position_kind.w);
    col.rotation = normalize(quat_mul(spin(w, P.dt), q));
    col.linear_friction = vec4<f32>(v, col.linear_friction.w);
    col.angular = vec4<f32>(w, 1.0);
    colliders[ci] = col;
    bodies[i] = b;
}

// ---- grid to particle with plasticity -------------------------------------

struct Svd {
    u: mat3x3<f32>,
    s: vec3<f32>,
    v: mat3x3<f32>,
}

fn jacobi(a: ptr<function, mat3x3<f32>>, v: ptr<function, mat3x3<f32>>, p: u32, q: u32) {
    let apq = (*a)[q][p];
    if abs(apq) < 1e-30 { return; }
    let theta = ((*a)[q][q] - (*a)[p][p]) / (2.0 * apq);
    let t = select(-1.0, 1.0, theta >= 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
    let c = 1.0 / sqrt(t * t + 1.0);
    let s = t * c;
    let colp = (*a)[p];
    let colq = (*a)[q];
    (*a)[p] = c * colp - s * colq;
    (*a)[q] = s * colp + c * colq;
    for (var k = 0u; k < 3u; k++) {
        let apk = (*a)[k][p];
        let aqk = (*a)[k][q];
        (*a)[k][p] = c * apk - s * aqk;
        (*a)[k][q] = s * apk + c * aqk;
    }
    let vp = (*v)[p];
    let vq = (*v)[q];
    (*v)[p] = c * vp - s * vq;
    (*v)[q] = s * vp + c * vq;
}

fn svd3(f: mat3x3<f32>) -> Svd {
    var a = transpose(f) * f;
    var v = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    for (var sweep = 0; sweep < 6; sweep++) {
        jacobi(&a, &v, 0u, 1u);
        jacobi(&a, &v, 0u, 2u);
        jacobi(&a, &v, 1u, 2u);
    }
    var d = vec3<f32>(a[0][0], a[1][1], a[2][2]);
    var c0 = v[0];
    var c1 = v[1];
    var c2 = v[2];
    if d.x < d.y { let t = d.x; d.x = d.y; d.y = t; let tc = c0; c0 = c1; c1 = tc; }
    if d.x < d.z { let t = d.x; d.x = d.z; d.z = t; let tc = c0; c0 = c2; c2 = tc; }
    if d.y < d.z { let t = d.y; d.y = d.z; d.z = t; let tc = c1; c1 = c2; c2 = tc; }
    let v0 = normalize(c0);
    let v1 = normalize(c1 - v0 * dot(v0, c1));
    let v2 = cross(v0, v1);
    let f0 = f * v0;
    let f1 = f * v1;
    let f2 = f * v2;
    let n0 = length(f0);
    let u0 = select(vec3<f32>(1.0, 0.0, 0.0), f0 / n0, n0 > 1e-20);
    let g1 = f1 - u0 * dot(u0, f1);
    let n1 = length(g1);
    let u1 = select(any_orthonormal(u0), g1 / n1, n1 > 1e-20);
    let u2 = cross(u0, u1);
    return Svd(mat3x3<f32>(u0, u1, u2), vec3<f32>(n0, dot(u1, f1), dot(u2, f2)), mat3x3<f32>(v0, v1, v2));
}

fn dp_alpha(phi_deg: f32) -> f32 {
    let s = sin(radians(phi_deg));
    return sqrt(2.0 / 3.0) * 2.0 * s / (3.0 - s);
}

fn dp_intercept(phi_deg: f32, cohesion: f32) -> f32 {
    let r = radians(phi_deg);
    return sqrt(2.0 / 3.0) * 6.0 * cohesion * cos(r) / (3.0 - sin(r));
}

struct Cone {
    alpha: f32,
    k: f32,
    tension: f32,
    // 1 for the Drucker-Prager cone, 0 for the Mohr-Coulomb pyramid
    cone: f32,
    // sin(phi) of the pyramid
    sin_phi: f32,
    // 2 c cos(phi)
    coulomb: f32,
}

fn cone_of(phi_deg: f32, cohesion: vec4<f32>) -> Cone {
    let alpha = dp_alpha(phi_deg);
    let k = dp_intercept(phi_deg, cohesion.x);
    let tension = select(cohesion.y, min(cohesion.y, k / (3.0 * alpha)), alpha > 0.0);
    let r = radians(phi_deg);
    return Cone(alpha, k, tension, cohesion.z, sin(r), 2.0 * cohesion.x * cos(r));
}

// Isochoric return of log strains `e` onto the Mohr-Coulomb pyramid at their
// trace: along (-1, 0, 1) in sorted principal strains onto the main face,
// or along two such directions onto the edge it would cross, multipliers
// clamped at zero. Returns the strains and the plastic step length in w.
fn mohr_coulomb(e: vec3<f32>, mu: f32, lambda: f32, cone: Cone) -> vec4<f32> {
    let s = cone.sin_phi;
    let tr = e.x + e.y + e.z;
    var i1 = 0u;
    var i2 = 1u;
    var i3 = 2u;
    var v = e;
    if v[i2] > v[i1] { let t = i1; i1 = i2; i2 = t; }
    if v[i3] > v[i2] { let t = i2; i2 = i3; i3 = t; }
    if v[i2] > v[i1] { let t = i1; i1 = i2; i2 = t; }
    let e1 = v[i1];
    let e2 = v[i2];
    let e3 = v[i3];
    let t1 = lambda * tr + 2.0 * mu * e1;
    let t2 = lambda * tr + 2.0 * mu * e2;
    let t3 = lambda * tr + 2.0 * mu * e3;
    let fa = t1 - t3 + (t1 + t3) * s - cone.coulomb;
    if fa <= 0.0 { return vec4<f32>(e, 0.0); }
    let d = fa / (4.0 * mu);
    var da = d;
    var db = 0.0;
    var extension = true;
    if !(e1 - d >= e2 && e2 >= e3 + d) {
        var fb = t2 - t3 + (t2 + t3) * s - cone.coulomb;
        var m = 2.0 * mu * (1.0 - s);
        if e1 - d >= e2 {
            fb = t1 - t2 + (t1 + t2) * s - cone.coulomb;
            m = 2.0 * mu * (1.0 + s);
            extension = false;
        }
        let det = 16.0 * mu * mu - m * m;
        da = max((4.0 * mu * fa - m * fb) / det, 0.0);
        db = max((4.0 * mu * fb - m * fa) / det, 0.0);
    }
    let step = select(vec3<f32>(-(da + db), db, da), vec3<f32>(-da, -db, da + db), extension);
    v[i1] = e1 + step.x;
    v[i2] = e2 + step.y;
    v[i3] = e3 + step.z;
    return vec4<f32>(v, length(step));
}

struct Projection {
    eps: vec3<f32>,
    vc: f32,
    plastic: f32,
}

// F_trial plus the change of the principal stretches from `strain` to `eps`
fn returned_gradient(f: mat3x3<f32>, svd: Svd, strain: vec3<f32>, eps: vec3<f32>) -> mat3x3<f32> {
    let a = max(abs(svd.s), vec3<f32>(1e-4));
    let d = a * (exp(eps - strain) - vec3<f32>(1.0)) + (a - svd.s);
    return f + svd.u * mat3x3<f32>(
        vec3<f32>(d.x, 0.0, 0.0),
        vec3<f32>(0.0, d.y, 0.0),
        vec3<f32>(0.0, 0.0, d.z),
    ) * transpose(svd.v);
}

// Log strain plus stored separation, mean stress capped at the tension limit,
// excess stored as separation; deviatoric part returned at that trace onto the
// Mohr-Coulomb pyramid, or radially onto the shifted Drucker-Prager cone.
fn project(strain: vec3<f32>, vc: f32, mu: f32, lambda: f32, cone: Cone) -> Projection {
    let eps = strain + vec3<f32>(vc / 3.0);
    let tr = eps.x + eps.y + eps.z;
    let cap = cone.tension / (lambda + 2.0 * mu / 3.0);
    let tr_e = min(tr, cap);
    let excess = max(tr - cap, 0.0);
    // stored separation is no new plastic strain
    let opened = max(excess - vc, 0.0);
    let dev = eps - vec3<f32>(tr / 3.0);
    if cone.cone < 0.5 {
        let trial = select(dev + vec3<f32>(tr_e / 3.0), eps, excess == 0.0);
        let r = mohr_coulomb(trial, mu, lambda, cone);
        return Projection(r.xyz, excess, sqrt(r.w * r.w + opened * opened / 3.0));
    }
    let norm = length(dev);
    let kappa = (3.0 * lambda + 2.0 * mu) / (2.0 * mu);
    let dgamma = max(norm + kappa * tr_e * cone.alpha - cone.k / (2.0 * mu), 0.0);
    if excess == 0.0 && (dgamma == 0.0 || norm <= 0.0) { return Projection(eps, 0.0, 0.0); }
    let shrink = select(0.0, min(dgamma, norm) / norm, norm > 0.0);
    return Projection(
        dev * (1.0 - shrink) + vec3<f32>(tr_e / 3.0),
        excess,
        sqrt(dgamma * dgamma + opened * opened / 3.0),
    );
}

// least weight of the nodes outside bodies from which a grain tells the density around it; less than
// this is a few nodes at the rim, whose mass is rounded, even to zero
const LEAST_SEEN: f32 = 0.01;
// share of a node's surroundings that no body fills from which its mass tells a density
const LEAST_FREE: f32 = 0.25;

// share of the soil around a node, weighted as the grains are, on its side of a face `s` cells away
fn inside(s: vec3<f32>) -> vec3<f32> {
    let c = clamp(s, vec3<f32>(-1.5), vec3<f32>(1.5));
    let far = 1.5 - abs(c);
    let rest = far * far * far / 6.0;
    let near = 0.5 + 0.75 * c - c * c * c / 3.0;
    return select(select(near, rest, c < vec3<f32>(-0.5)), 1.0 - rest, c > vec3<f32>(0.5));
}

// share of a grain's surroundings that lies inside the domain, for its weights on the nodes from
// `first` on
fn room(first: vec3<f32>, w: array<vec3<f32>, 3>) -> f32 {
    var part = vec3<f32>(0.0);
    for (var i = 0; i < 3; i++) {
        let x = first + f32(i) * P.dx;
        part += w[i] * (inside((x - P.domain_min.xyz) * P.inv_dx) + inside((P.domain_max.xyz - x) * P.inv_dx) - 1.0);
    }
    return part.x * part.y * part.z;
}

// Spacing of the numbers around `x` by axis, read from the exponent; at least 2^-40 m. A grain moves
// by whole spacings, so the rest is known without taking a rounded sum apart again, which shader
// compilers simplify to nothing. A grain that passes a power of two on its way out can lose half of
// the wider spacing there, once.
fn place_unit(x: vec3<f32>) -> vec3<f32> {
    let exponent = max(bitcast<vec3<u32>>(x) & vec3<u32>(0x7f800000u), vec3<u32>(110u << 23u));
    return bitcast<vec3<f32>>(exponent - vec3<u32>(23u << 23u));
}

@compute @workgroup_size(WG)
fn g2p(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.count || is_frozen(p) { return; }
    let xw = px[p];
    let xp = (xw.xyz - P.origin) * P.inv_dx;
    let base = floor(xp - 0.5);
    let fx = xp - base;
    var w = bspline(fx);
    let b = vec3<i32>(base);
    var vel = vec3<f32>(0.0);
    var around = 0.0;
    var seen = 0.0;
    var bm = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let slots = stencil_slots(b);
    for (var i = 0; i < 3; i++) {
        for (var j = 0; j < 3; j++) {
            for (var k = 0; k < 3; k++) {
                let weight = w[i].x * w[j].y * w[k].z;
                let dpos = (vec3<f32>(f32(i), f32(j), f32(k)) - fx) * P.dx;
                let n = stencil_node(slots, b, b + vec3<i32>(i, j, k));
                if n == NO_SLOT { continue; }
                if gv[n].w >= 0.0 {
                    around += gv[n].w * weight;
                    seen += weight;
                }
                let g = gv[n].xyz * weight;
                vel += g;
                bm += mat3x3<f32>(g * dpos.x, g * dpos.y, g * dpos.z);
            }
        }
    }
    let cmat = bm * (4.0 * P.inv_dx * P.inv_dx);
    //@tight
    let word = ps[2u * p + 1u].w;
    let heavy = material_of(word);
    var grain_mass = heavy.elastic.z * P.particle_volume;
    if word >= 256.0 { grain_mass *= natural(heavy, word).z; }
    let was_in = sunk_of(p);
    var pressed = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    vel = slow(was_in, xw.xyz, vel, grain_mass, cmat, &pressed);
    if was_in.body != 0u && seen > LEAST_SEEN {
        let density = around * P.inv_dx * P.inv_dx * P.inv_dx / (seen * room(P.origin + base * P.dx, w));
        let had = mat3x3<f32>(pf[3u * p].xyz, pf[3u * p + 1u].xyz, pf[3u * p + 2u].xyz);
        let own = determinant(had) * exp(pv[p].w);
        pressed += settle(was_in, density * P.particle_volume / grain_mass * own, xw.xyz);
    }
    //@end
    let f0 = pf[3u * p];
    let f1 = pf[3u * p + 1u];
    let f2 = pf[3u * p + 2u];
    var x = xw.xyz + P.dt * vel;
    var carried = vec3<f32>(f0.w, f1.w, f2.w);
    if P.exact != 0u {
        let way = P.dt * vel + carried;
        let unit = place_unit(xw.xyz);
        let moved = round(way / unit) * unit;
        x = xw.xyz + moved;
        carried = way - moved;
    }
    //@tight
    let now_in = sink(was_in, xw.xyz, x);
    //@end
    let speed = vel;
    for (var a = 0; a < 3; a++) {
        if x[a] < P.domain_min[a] { x[a] = P.domain_min[a]; vel[a] = max(vel[a], 0.0); carried[a] = 0.0; }
        if x[a] > P.domain_max[a] { x[a] = P.domain_max[a]; vel[a] = min(vel[a], 0.0); carried[a] = 0.0; }
    }
    let ident = mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0));
    //@tight
    let f_trial = (ident + P.dt * (cmat + pressed)) * mat3x3<f32>(f0.xyz, f1.xyz, f2.xyz);
    //@else
    let f_trial = (ident + P.dt * cmat) * mat3x3<f32>(f0.xyz, f1.xyz, f2.xyz);
    //@end

    let material = ps[2u * p + 1u].w;
    let mat = material_of(material);
    let mu = mat.elastic.x;
    let lambda = mat.elastic.y;
    let s0 = ps[2u * p];
    var phi = mat.elastic.w;
    if mat.hardening.x >= 0.0 {
        let h = mat.hardening;
        phi = h.x + (h.y * s0.w - h.w) * exp(-h.z * s0.w);
    }
    var hold = mat.cohesion;
    if material >= 256.0 {
        let own = natural(mat, material);
        hold = vec4<f32>(hold.xy * own.x, hold.zw);
        phi *= own.y;
    }
    let svd = svd3(f_trial);
    let strain = log(max(abs(svd.s), vec3<f32>(1e-4)));
    let left = clamp(1.0 - mat.cohesion.w * s0.w, 0.0, 1.0);
    var open = pv[p].w;
    if mat.tear.y > 0.0 && mat.cohesion.w > 0.0 && left <= 0.0 && seen > LEAST_SEEN {
        let density = around * P.inv_dx * P.inv_dx * P.inv_dx / (seen * room(P.origin + base * P.dx, w));
        open = max(min(open, mat.tear.z), log(mat.tear.y / density));
    }
    let pr = project(strain, open, mu, lambda, cone_of(phi, vec4<f32>(hold.xy * left, hold.zw)));
    let f_new = returned_gradient(f_trial, svd, strain, pr.eps);
    let td = vec3<f32>(lambda * (pr.eps.x + pr.eps.y + pr.eps.z)) + 2.0 * mu * pr.eps;
    var counted = pr.plastic;
    if mat.tear.x > 0.0 {
        let high = max(td.x, max(td.y, td.z));
        let low = min(td.x, min(td.y, td.z));
        let normal = -0.5 * (high + low) - 0.5 * (high - low) * sin(radians(phi));
        counted *= clamp(1.0 - normal * mat.tear.x, 0.0, 1.0);
    }
    let tau = svd.u * mat3x3<f32>(
        vec3<f32>(td.x, 0.0, 0.0),
        vec3<f32>(0.0, td.y, 0.0),
        vec3<f32>(0.0, 0.0, td.z),
    ) * transpose(svd.u);

    // told before the limits of the domain are all that is left of such a place; the grain stays
    // where it was and keeps the speed that is no number
    if broken(speed) || broken(f_new[0]) || broken(f_new[1]) || broken(f_new[2])
        || broken(vec3<f32>(pr.vc, s0.w + counted, 0.0)) {
        atomicAdd(&counters[3], 1u);
        let had = !(broken(f0.xyz) || broken(f1.xyz) || broken(f2.xyz)
            || broken(vec3<f32>(pv[p].w, s0.w, 0.0)));
        if had && atomicAdd(&counters[4], 1u) == 0u {
            for (var a = 0u; a < 3u; a++) { atomicStore(&counters[5u + a], bitcast<u32>(xw[a])); }
        }
        x = xw.xyz;
        vel = speed;
        carried = vec3<f32>(0.0);
    }

    px[p] = vec4<f32>(x, xw.w);
    pv[p] = vec4<f32>(vel, pr.vc);
    for (var c = 0u; c < 3u; c++) {
        pc_words[3u * p + c] = vec4<f32>(cmat[c], pc_words[3u * p + c].w);
    }
    //@tight
    pc_words[3u * p].w = now_in.depth;
    pc_words[3u * p + 1u].w = sunk_word(now_in);
    //@end
    for (var c = 0u; c < 3u; c++) { pf[3u * p + c] = vec4<f32>(f_new[c], carried[c]); }
    ps[2u * p] = vec4<f32>(tau[0][0], tau[1][1], tau[2][2], s0.w + counted);
    ps[2u * p + 1u] = vec4<f32>(tau[1][0], tau[2][0], tau[2][1], material);
}

// ---- reordering by grid block ---------------------------------------------

fn cell_key(p: u32) -> u32 {
    let cf = clamp(floor((px[p].xyz - P.origin) * P.inv_dx), vec3<f32>(0.0), vec3<f32>(P.dims - 1u));
    let c = vec3<u32>(cf);
    let blocks = (P.dims + 3u) / 4u;
    let blk = c / 4u;
    let local = c % 4u;
    return ((blk.z * blocks.y + blk.y) * blocks.x + blk.x) * 64u + local.x + 4u * local.y + 16u * local.z;
}

// sort keys that move the grains of leaving tiles, tile by tile, and then the
// frozen grains behind all others; counts the grains of every leaving tile
@compute @workgroup_size(WG)
fn leaving_keys(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.sort_len { return; }
    ids[p] = p;
    keys[p] = 0xffffffffu;
    if p >= P.count { return; }
    let n = tile_count();
    let totals = tile_words() * u32(n.x * n.y);
    if is_frozen(p) {
        keys[p] = 0xfffffffeu;
        atomicAdd(&tiles[totals + 2u], 1u);
        return;
    }
    let t = owner_tile(ground_place(p));
    if tile_mark(t) == LEAVING {
        let i = u32(t.y * n.x + t.x);
        keys[p] = 0x80000000u + i;
        atomicAdd(&tiles[tile_words() * i], 1u);
        atomicAdd(&tiles[totals + 1u], 1u);
    } else {
        keys[p] = cell_key(p) >> 1u;
    }
}

@compute @workgroup_size(WG)
fn sort_keys(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let p = thread_index(gid, nwg);
    if p >= P.sort_len { return; }
    ids[p] = p;
    if p >= P.count {
        keys[p] = 0xffffffffu;
        return;
    }
    keys[p] = cell_key(p);
}

// One property of every grain is written elsewhere in the new order, as whole words so that every
// bit arrives as it was.
@group(1) @binding(0) var<storage, read> rows_from: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read_write> rows_to: array<vec4<u32>>;
@group(1) @binding(0) var<storage, read> words_from: array<u32>;
@group(1) @binding(1) var<storage, read_write> words_to: array<u32>;
@group(1) @binding(2) var<storage, read> order: array<u32>;

// rows of four words that the property has in each grain
override ROWS: u32 = 1u;

@compute @workgroup_size(WG)
fn reorder_rows(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = thread_index(gid, nwg);
    if i >= P.count { return; }
    let s = order[i];
    for (var r = 0u; r < ROWS; r++) { rows_to[ROWS * i + r] = rows_from[ROWS * s + r]; }
}

@compute @workgroup_size(WG)
fn reorder_words(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = thread_index(gid, nwg);
    if i >= P.count { return; }
    words_to[i] = words_from[order[i]];
}
