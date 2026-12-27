struct StopSet {
    signs: array<f32, STOP_SET_ROWS>,
    impulses: array<f32, STOP_SET_ROWS>,
    active_rows: array<u32, STOP_SET_ROWS>,
    active_count: u32,
    factor: array<array<f32, STOP_SET_ROWS>, STOP_SET_ROWS>,
}
const STOP_SET_SETTLED: u32 = 0u;
const STOP_SET_DEPENDENT: u32 = 1u;
const STOP_SET_OPEN: u32 = 2u;

// Active-set impulses that hold `velocity + gram * impulse` inside `[lo, hi]`; equal bounds stay active with either sign.
fn stop_set_solve(
    rows: u32, pivot: f32,
    gram: ptr<function, array<array<f32, STOP_SET_ROWS>, STOP_SET_ROWS>>,
    velocity: ptr<function, STOP_SET_BOUNDS>,
    lo: ptr<function, STOP_SET_BOUNDS>, hi: ptr<function, STOP_SET_BOUNDS>,
    stops: ptr<function, StopSet>,
) -> u32 {
    (*stops).active_count = 0u;
    for (var r = 0u; r < rows; r += 1u) {
        (*stops).signs[r] = 0.0;
        (*stops).impulses[r] = 0.0;
        if (*lo)[r] == (*hi)[r] {
            (*stops).signs[r] = 1.0;
            (*stops).active_rows[(*stops).active_count] = r;
            (*stops).active_count += 1u;
        }
    }
    for (var iteration = 0u; iteration < 4u*rows*rows+1u; iteration += 1u) {
        var entering = rows;
        var entering_sign = 0.0;
        var worst = 0.0;
        for (var r = 0u; r < rows; r += 1u) {
            if (*stops).signs[r] != 0.0 { continue; }
            var v = (*velocity)[r];
            for (var c = 0u; c < rows; c += 1u) { v += (*gram)[r][c] * (*stops).signs[c] * (*stops).impulses[c]; }
            let residual = max((*lo)[r]-v, v-(*hi)[r]);
            let tolerance = 1e-7 * (1.0 + abs((*velocity)[r]));
            if residual > tolerance && residual / sqrt((*gram)[r][r]) > worst {
                entering = r;
                entering_sign = select(-1.0, 1.0, v < (*lo)[r]);
                worst = residual / sqrt((*gram)[r][r]);
            }
        }
        if entering == rows && !(iteration == 0u && (*stops).active_count > 0u) { return STOP_SET_SETTLED; }
        if entering < rows {
            (*stops).signs[entering] = entering_sign;
            (*stops).active_rows[(*stops).active_count] = entering;
            (*stops).active_count += 1u;
        }
        var solved = false;
        for (var retry = 0u; retry <= rows; retry += 1u) {
            let count = (*stops).active_count;
            var solution: array<f32, STOP_SET_ROWS>;
            for (var r = 0u; r < count; r += 1u) {
                let row = (*stops).active_rows[r];
                for (var c = 0u; c <= r; c += 1u) {
                    let col = (*stops).active_rows[c];
                    var value = (*gram)[row][col] * (*stops).signs[row] * (*stops).signs[col];
                    for (var d = 0u; d < c; d += 1u) { value -= (*stops).factor[r][d] * (*stops).factor[c][d]; }
                    if r == c {
                        if !(value > pivot*(*gram)[row][row]) { return STOP_SET_DEPENDENT; }
                        (*stops).factor[r][c] = sqrt(value);
                    } else { (*stops).factor[r][c] = value / (*stops).factor[c][c]; }
                }
                let bound = select((*hi)[row], (*lo)[row], (*stops).signs[row] > 0.0);
                var rhs = (*stops).signs[row] * (bound - (*velocity)[row]);
                for (var c = 0u; c < r; c += 1u) { rhs -= (*stops).factor[r][c] * solution[c]; }
                solution[r] = rhs / (*stops).factor[r][r];
            }
            var trial: array<f32, STOP_SET_ROWS>;
            var positive = true;
            for (var back = 0u; back < count; back += 1u) {
                let r = count - 1u - back;
                var value = solution[r];
                for (var c = r+1u; c < count; c += 1u) { value -= (*stops).factor[c][r] * solution[c]; }
                solution[r] = value / (*stops).factor[r][r];
                let row = (*stops).active_rows[r];
                trial[row] = solution[r];
                positive = positive && ((*lo)[row] == (*hi)[row] || solution[r] > 0.0);
            }
            if positive { (*stops).impulses = trial; solved = true; break; }
            // The first row to reach zero on the way to `trial` leaves the active set.
            var alpha = 1.0;
            var blocking = rows;
            for (var r = 0u; r < count; r += 1u) {
                let row = (*stops).active_rows[r];
                let impulse = (*stops).impulses[row];
                if (*lo)[row] != (*hi)[row] && trial[row] <= 0.0 {
                    var step = 0.0;
                    if impulse != 0.0 { step = impulse / (impulse-trial[row]); }
                    if blocking == rows || step < alpha { alpha = step; blocking = row; }
                }
            }
            var retained = 0u;
            for (var r = 0u; r < count; r += 1u) {
                let row = (*stops).active_rows[r];
                let impulse = (*stops).impulses[row];
                let moved = impulse + alpha * (trial[row]-impulse);
                (*stops).impulses[row] = moved;
                if (*lo)[row] == (*hi)[row] || (row != blocking && moved > 0.0) {
                    (*stops).active_rows[retained] = row;
                    retained += 1u;
                } else {
                    (*stops).impulses[row] = 0.0;
                    (*stops).signs[row] = 0.0;
                }
            }
            (*stops).active_count = retained;
        }
        if !solved { return STOP_SET_OPEN; }
    }
    return STOP_SET_OPEN;
}
