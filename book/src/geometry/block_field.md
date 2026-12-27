# Block terrain

`crates/molla-geometry/src/block_field.rs` holds terrain made of level columns on a square
grid: steps, plates, pits and stepped hills. `BlockField` stores one height per column and is
stored once, however many robots walk on it.

```rust
let field = BlockField::new(nx, nz, cell, [x0, z0], heights)?;
field.height(x, z);
field.sphere(centre, radius, margin, &mut |contact| ..);
field.capsule(a, b, radius, margin, &mut |contact| ..);
```

Each contact has a point, a normal out of the terrain and a separation, negative for an
overlap. With `margin` above zero, contacts are also listed before they touch.

## Which contacts are listed

- A sphere has one contact for each face, edge or corner that faces its centre.
- A capsule has those of its two end spheres, and one for each convex edge and corner that its
  axis passes.
- Columns of the same height form one surface. Their shared borders give no contact, so a sole
  slides over them without catching.
- A centre inside a column leaves by the nearest face that is open.
- Outside the grid the border columns go on.

## Checks

`crates/molla-geometry/tests/block_field.rs` compares the nearest contact with a separate
distance to the columns, slides a sole over level borders, presses a foot against a riser, and
holds a foot that is half on a step from that step alone.

One physics step of a humanoid took the same time on one large column, on level columns of
0.1 m and on stepped terrain (74 to 76 µs, one thread of a busy machine).
