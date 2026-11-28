function [lb, info, exitflag, fval] = get_lb2_diag(g, k, vHb, eb, opts)
%GET_LB2_DIAG DEBtool get_lb2 with its fzero exit flag and residual exposed.
%
%   [lb, info, exitflag, fval] = get_lb2_diag(g, k, vHb, eb, opts)
%
% Same algorithm as DEBtool animal/get_lb2.m (shooting with ode23s, fzero
% started at lb0 = vHb^(1/3), no bracket), called as get_lb2([g k vHb], eb).
%   info      what get_lb2 returns: fzero's exit flag, or 0 if lb < 0, lb > 1 or NaN
%   exitflag  fzero's exit flag (NaN if fzero was not called); 1 = converged,
%             -3 NaN/Inf met, -4 complex value, -5 possible singular point, -6 no sign change
%   fval      residual at lb
%   opts      odeset options for ode23s ([] = defaults, as in get_lb2)
% Requires DEBtool on the path (beta0). The T14 recheck reproduced DEBtool's
% get_lb2 outputs bit-for-bit on 22 rows with opts = [].
% get_lb2 returns the exact solution vHb^(1/3) for k == 1; so does this copy.

if nargin < 5
    opts = [];
end
lb = vHb^(1/3); exitflag = NaN; fval = NaN; info = 1;
if k == 1
    exitflag = 1; fval = 0; return;
end
xb = g / (eb + g); xb3 = xb^(1/3);
fn = @(l) shoot(l, xb, xb3, g, vHb, k, opts);
if isnan(fn(lb))
    info = 0; return;
end
[lb, fval, exitflag] = fzero(fn, lb);
info = exitflag;
if lb < 0 || lb > 1 || isnan(lb)
    info = 0;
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
