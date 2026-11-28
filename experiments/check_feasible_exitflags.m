function check_feasible_exitflags(debtool_dir, varargin)
%CHECK_FEASIBLE_EXITFLAGS Rerun get_lb2 on every feasible-labelled split row (T17).
%
%   check_feasible_exitflags(debtool_dir)
%   check_feasible_exitflags(debtool_dir, 'maxRows', 50, 'maxTime', 6, 'outFile', path)
%
% Run from the repository root, e.g.
%   matlab -batch "addpath('experiments'); check_feasible_exitflags('C:/path/to/DEBtool_M')"
%
% The supplied dataset's generator accepted any nonzero get_lb2 `info`, which
% is fzero's exit flag. A failed fzero run that stopped inside (0, f) and
% happened to satisfy both birth conditions would have produced a false
% feasible label. This script recomputes each feasible row with the same
% algorithm (get_lb2_diag, default ODE options) and records fzero's exit
% flag. It reads data/processed/{train,val,test}.csv and never modifies them.
%
% Output: one CSV line per row, appended as results arrive, to
% results/runs/t17_feasible_exitflags/exitflags.csv by default. Rerunning
% resumes: rows already in the file are skipped. Columns:
%   row          0-based index in concat(train, val, test), as in audit_analytical_bounds.py
%   split, split_row (0-based), g, k, v_Hb, f, lb_stored
%   status       ok | timeout | error
%   lb, info, exitflag, fval   from get_lb2_diag
%   label        generator rule on the rerun lb: lb < f and k v_Hb < f/(g+f) lb^2 (g+lb)
%   p6_ok        lambda_b = lb/f inside the (P6) bracket (lambda_b < 1)
%   rel_diff_lb  |lb - lb_stored| / lb_stored
%   seconds
% Options: maxRows (default Inf; use a small value for a smoke test),
% maxTime (s per row, default 6 = the generator's budget), outFile.

p = inputParser;
p.addParameter('maxRows', Inf);
p.addParameter('maxTime', 6);
p.addParameter('outFile', fullfile('results', 'runs', 't17_feasible_exitflags', 'exitflags.csv'));
p.parse(varargin{:});
opt = p.Results;

root = pwd;
if ~isfile(fullfile(root, 'data', 'processed', 'train.csv'))
    error('Run from the repository root (data/processed/train.csv not found).');
end
addpath(fullfile(root, 'experiments'));
addpath(genpath(debtool_dir));

rows = load_feasible(root);
if isfinite(opt.maxRows)
    rows = rows(1:min(opt.maxRows, height(rows)), :);
end

outDir = fileparts(opt.outFile);
if ~isfolder(outDir)
    mkdir(outDir);
end
header = 'row,split,split_row,g,k,v_Hb,f,lb_stored,status,lb,info,exitflag,fval,label,p6_ok,rel_diff_lb,seconds';
done = [];
if isfile(opt.outFile)
    prev = readtable(opt.outFile, 'TextType', 'string');
    if height(prev) > 0
        done = prev.row;
    end
    fid = fopen(opt.outFile, 'a');
else
    fid = fopen(opt.outFile, 'w');
    fprintf(fid, '%s\n', header);
end
cleanup = onCleanup(@() fclose(fid));
todo = rows(~ismember(rows.row, done), :);
fprintf('%d feasible rows, %d already done, %d to run -> %s\n', height(rows), numel(done), height(todo), opt.outFile);
if isempty(todo)
    return;
end

pool = gcp('nocreate');
if isempty(pool)
    pool = parpool('Processes');
end
parfevalOnAll(pool, @addpath, 0, fullfile(root, 'experiments'));
parfevalOnAll(pool, @addpath, 0, genpath(debtool_dir));

nWorkers = pool.NumWorkers;
running = struct('future', {}, 'idx', {}, 'start', {});
next = 1; nDone = 0; tStart = tic;
while next <= height(todo) || ~isempty(running)
    while numel(running) < nWorkers && next <= height(todo)
        r = todo(next, :);
        running(end + 1) = struct('future', parfeval(pool, @get_lb2_diag, 4, r.g, r.k, r.v_Hb, r.f, []), ...
                                  'idx', next, 'start', tic); %#ok<AGROW>
        next = next + 1;
    end
    j = 1;
    while j <= numel(running)
        fut = running(j);
        r = todo(fut.idx, :);
        if strcmp(fut.future.State, 'finished')
            try
                [lb, info, flag, fval] = fetchOutputs(fut.future);
                write_row(fid, r, "ok", lb, info, flag, fval, toc(fut.start));
            catch ME
                write_row(fid, r, "error", NaN, NaN, NaN, NaN, toc(fut.start));
                fprintf('row %d error: %s\n', r.row, ME.message);
            end
        elseif toc(fut.start) > opt.maxTime
            cancel(fut.future);
            write_row(fid, r, "timeout", NaN, NaN, NaN, NaN, opt.maxTime);
        else
            j = j + 1;
            continue;
        end
        running(j) = [];
        nDone = nDone + 1;
        if mod(nDone, 2000) == 0
            fprintf('%d / %d rows (%.0f s)\n', nDone, height(todo), toc(tStart));
        end
    end
    pause(0.01);
end
fprintf('Finished %d rows in %.0f s -> %s\n', nDone, toc(tStart), opt.outFile);
end

function rows = load_feasible(root)
% Concatenate train, val, test in that order (same row index as the Python audit).
splits = ["train", "val", "test"];
parts = cell(1, 3); offset = 0;
for s = 1:3
    t = readtable(fullfile(root, 'data', 'processed', splits(s) + ".csv"), ...
                  'TextType', 'string', 'VariableNamingRule', 'preserve');
    n = height(t);
    rb = lower(string(t.reached_birth)) == "true";
    parts{s} = table((offset:offset + n - 1)', repmat(splits(s), n, 1), (0:n - 1)', ...
                     t.g, t.k, t.v_Hb, t.f, t.lb, ...
                     'VariableNames', {'row', 'split', 'split_row', 'g', 'k', 'v_Hb', 'f', 'lb_stored'});
    parts{s} = parts{s}(rb, :);
    offset = offset + n;
end
rows = vertcat(parts{:});
end

function write_row(fid, r, status, lb, info, flag, fval, secs)
label = isfinite(lb) && lb < r.f && r.k * r.v_Hb < r.f / (r.g + r.f) * lb^2 * (r.g + lb);
lam = lb / r.f; nu = r.v_Hb / r.f^3;
edges = sort([nu^(1/3), (r.k * nu)^(1/3)]);
p6_ok = isfinite(lb) && lam < 1 && lam >= edges(1) && lam <= edges(2);
fprintf(fid, '%d,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%.17g,%d,%d,%.17g,%d,%d,%.6g,%.4f\n', ...
        r.row, r.split, r.split_row, r.g, r.k, r.v_Hb, r.f, r.lb_stored, status, ...
        lb, info, flag, fval, label, p6_ok, abs(lb - r.lb_stored) / r.lb_stored, secs);
end
