function bracketed_birth_check(debtool_dir, in_csv, out_csv)
%BRACKETED_BIRTH_CHECK Decide birth feasibility with a (P6)-bracketed root search (T14).
%
%   bracketed_birth_check(debtool_dir, in_csv, out_csv)
%
% in_csv needs columns g, k, v_Hb, f, and optionally group. For each row, solves
% get_lb2's shooting equation (same ODE, default ode23s options) with fzero
% bracketed by the (P6) interval for lambda_b <= 1:
%   min(nu^(1/3), (k nu)^(1/3)) < lambda_b < min(1, max(nu^(1/3), (k nu)^(1/3))),
% with lb = f lambda_b. A sign change gives the root; the generator's birth rule
% then gives the label. With no sign change no birth length with lambda_b <= 1
% exists, so the point is infeasible: for k <= 1, Phi increases on (0, 1]
% (Lemma 5) and every lambda_b < 1 is viable (Theorem 1).
% This is a diagnostic: it does not change any label.

addpath(genpath(debtool_dir));
t = readtable(in_csv, 'TextType', 'string');
if ~ismember('group', t.Properties.VariableNames)
    t.group = repmat("all", height(t), 1);
end
fid = fopen(out_csv, 'w');
fprintf(fid, 'idx,group,g,k,v_Hb,f,lb,lambda_b,exitflag,root_found,feasible\n');
for i = 1:height(t)
    g = t.g(i); k = t.k(i); vHb = t.v_Hb(i); f = t.f(i);
    nu = vHb / f^3; e = sort([nu^(1/3), (k * nu)^(1/3)]);
    lo = f * e(1) * (1 + 1e-9); hi = f * min(1, e(2)) * (1 - 1e-9);
    xb = g / (f + g); xb3 = xb^(1/3);
    fn = @(l) shoot(l, xb, xb3, g, vHb, k);
    lb = NaN; flag = NaN; root = 0; feasible = 0;
    if lo < hi
        flo = fn(lo); fhi = fn(hi);
        if isfinite(flo) && isfinite(fhi) && sign(flo) ~= sign(fhi)
            [lb, ~, flag] = fzero(fn, [lo, hi]);
            root = 1;
            feasible = lb < f && k * vHb < f / (g + f) * lb^2 * (g + lb);
        end
    end
    fprintf(fid, '%d,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.6g,%g,%d,%d\n', ...
            i, t.group(i), g, k, vHb, f, lb, lb / f, flag, root, feasible);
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
