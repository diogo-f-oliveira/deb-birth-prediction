function get_lb2_recheck(debtool_dir, in_csv, out_csv)
%GET_LB2_RECHECK Diagnose get_lb2 on selected rows (T14). Read-only: no labels change.
%
%   get_lb2_recheck(debtool_dir, in_csv, out_csv)
%
% Rows come from experiments/select_get_lb2_recheck.py. For each row:
%   orig    DEBtool get_lb2([g k v_Hb], f), exactly as the generator calls it
%   dflt    a copy of the get_lb2 algorithm that also returns fzero's exit flag
%           and residual; default odeset tolerances (should reproduce orig)
%   tight   the same copy with odeset('RelTol',1e-8,'AbsTol',1e-12)
% get_lb2 returns fzero's exit flag as `info`; the generator treats any nonzero
% value as success. Negative flags mean fzero did not converge cleanly:
% -3 NaN/Inf met, -4 complex value, -5 possible singular point, -6 no sign change.
% The label rule is the generator's: lb < f and k v_Hb < f/(g+f) lb^2 (g+lb).
% p6_ok checks the (P6) bracket for k > 1: lambda_b^3/k < nu_b < lambda_b^3.
% Results are appended row by row so partial output survives an interruption.

addpath(genpath(debtool_dir));
rows = readtable(in_csv, 'TextType', 'string');
tight = odeset('RelTol', 1e-8, 'AbsTol', 1e-12);

fid = fopen(out_csv, 'w');
fprintf(fid, ['row,method,lb,info,exitflag,fval,label,p6_ok,seconds\n']);
for i = 1:height(rows)
    g = rows.g(i); k = rows.k(i); vHb = rows.v_Hb(i); f = rows.f(i);

    t0 = tic; [lb, info] = get_lb2([g, k, vHb], f);
    write_row(fid, rows.row(i), 'orig', lb, info, NaN, NaN, g, k, vHb, f, toc(t0));

    t0 = tic; [lb, info, flag, fval] = lb2_copy(g, k, vHb, f, []);
    write_row(fid, rows.row(i), 'dflt', lb, info, flag, fval, g, k, vHb, f, toc(t0));

    t0 = tic; [lb, info, flag, fval] = lb2_copy(g, k, vHb, f, tight);
    write_row(fid, rows.row(i), 'tight', lb, info, flag, fval, g, k, vHb, f, toc(t0));

    t0 = tic; [lb, info, flag, fval] = lb2_bracketed(g, k, vHb, f);
    write_row(fid, rows.row(i), 'brkt', lb, info, flag, fval, g, k, vHb, f, toc(t0));
    fprintf('row %d done\n', rows.row(i));
end
fclose(fid);
end

function write_row(fid, row, method, lb, info, flag, fval, g, k, vHb, f, secs)
label = isfinite(lb) && lb < f && k * vHb < f / (g + f) * lb^2 * (g + lb);
lam = lb / f; nu = vHb / f^3;
p6_ok = isfinite(lb) && lam < 1 && lam^3 / k < nu && nu < lam^3;
fprintf(fid, '%d,%s,%.17g,%d,%d,%.17g,%d,%d,%.4f\n', row, method, lb, info, flag, fval, label, p6_ok, secs);
end

function [lb, info, flag, fval] = lb2_copy(g, k, vHb, eb, opts)
% Same algorithm as DEBtool get_lb2 (shooting with fzero from lb0 = vHb^(1/3)),
% returning fzero's exit flag and residual, with optional ODE options.
lb = vHb^(1/3); flag = NaN; fval = NaN; info = 1;
xb = g / (eb + g); xb3 = xb^(1/3);
fn = @(l) shoot(l, xb, xb3, g, vHb, k, opts);
if isnan(fn(lb))
    info = 0; return;
end
[lb, fval, flag] = fzero(fn, lb);
info = flag;
if lb < 0 || lb > 1 || isnan(lb)
    info = 0;
end
end

function [lb, info, flag, fval] = lb2_bracketed(g, k, vHb, eb)
% Same residual and default ODE options, but fzero is bracketed by the (P6)
% interval for k > 1, f nu^(1/3) < lb < f (k nu)^(1/3) (lb = f lambda_b), shrunk
% by 1e-9 relative. info = 0 when the residual has no sign change there.
xb = g / (eb + g); xb3 = xb^(1/3); nu = vHb / eb^3;
fn = @(l) shoot(l, xb, xb3, g, vHb, k, []);
lo = eb * nu^(1/3) * (1 + 1e-9); hi = eb * min(1, (k * nu)^(1/3)) * (1 - 1e-9);
flo = fn(lo); fhi = fn(hi);
lb = NaN; flag = NaN; fval = NaN; info = 0;
if isfinite(flo) && isfinite(fhi) && sign(flo) ~= sign(fhi)
    [lb, fval, flag] = fzero(fn, [lo, hi]);
    info = flag;
end
end

function r = shoot(lb, xb, xb3, g, vHb, k, opts)
[~, y] = ode23s(@(x, y) dget(x, y, lb, xb, xb3, g, k), [1e-10, xb], 0, opts);
r = y(end) - xb * g * vHb / lb^3;
end

function dy = dget(x, y, lb, xb, xb3, g, k)
x3 = x^(1/3);
l = x3 / (xb3 / lb - beta0(x, xb) / 3 / g);
dy = l + g - y * (k - x) / (1 - x) * l / g / x;
end
