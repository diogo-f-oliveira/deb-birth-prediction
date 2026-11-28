function verify_stored_lb(debtool_dir, in_csv, out_csv)
%VERIFY_STORED_LB Check that stored lengths at birth are roots of get_lb2's equation (T17).
%
%   verify_stored_lb(debtool_dir, in_csv, out_csv)
%
% in_csv needs columns row, g, k, v_Hb, f, lb_stored (e.g. not_reproduced.csv
% from experiments/analyze_feasible_exitflags.py). For each row, evaluates the
% get_lb2 shooting residual (same ODE and default ode23s options) at lb_stored
% and at lb_stored*(1 -/+ 1e-4). A sign change brackets a genuine root next to
% the stored value; fzero on that bracket gives lb_brkt.
% Output columns: row, r_lo, r_at, r_hi, root_bracketed, lb_brkt, rel_diff.

addpath(genpath(debtool_dir));
t = readtable(in_csv, 'TextType', 'string');
fid = fopen(out_csv, 'w');
fprintf(fid, 'row,r_lo,r_at,r_hi,root_bracketed,lb_brkt,rel_diff\n');
for i = 1:height(t)
    g = t.g(i); k = t.k(i); vHb = t.v_Hb(i); f = t.f(i); lb = t.lb_stored(i);
    xb = g / (f + g); xb3 = xb^(1/3);
    fn = @(l) shoot(l, xb, xb3, g, vHb, k);
    lo = lb * (1 - 1e-4); hi = lb * (1 + 1e-4);
    rl = fn(lo); ra = fn(lb); rh = fn(hi);
    ok = isfinite(rl) && isfinite(rh) && sign(rl) ~= sign(rh);
    lbb = NaN;
    if ok
        lbb = fzero(fn, [lo, hi]);
    end
    fprintf(fid, '%d,%.6g,%.6g,%.6g,%d,%.17g,%.6g\n', t.row(i), rl, ra, rh, ok, lbb, abs(lbb - lb) / lb);
end
fclose(fid);
end

function r = shoot(lb, xb, xb3, g, vHb, k)
[~, y] = ode23s(@(x, y) dget(x, y, lb, xb, xb3, g, k), [1e-10, xb], 0, []);
r = y(end) - xb * g * vHb / lb^3;
end

function dy = dget(x, y, lb, xb, xb3, g, k)
l = x^(1/3) / (xb3 / lb - beta0(x, xb) / 3 / g);
dy = l + g - y * (k - x) / (1 - x) * l / g / x;
end
