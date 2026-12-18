%% Make mbim multiresolution volume cache from Imaris file to make
%% visualization. Can then reload "mbim = blockedImage(dataPath)"
clear all 
close all

%% ── INPUT / OUTPUT ───────────────────────────────────────────────────────────
imsfile    = % path to imaris file
outputpath = % path to outputdirectory
if ~exist(outputpath,'dir'); mkdir(outputpath); end

% Which Imaris resolution level / timepoint / channel to read.
% ResolutionLevel 0 is full resolution (label IDs are exact -- use for hiding).
imsRes     = 0;
imsTime    = 0;
imsChannel = 1;

% Render the whole volume (1) or the manual crop further below (0).
useFullExtent = 1;

%% ── READ DIMENSIONS ──────────────────────────────────────────────────────────
[nY, nX, nZ, ds] = imarisDims(imsfile, imsRes, imsTime, imsChannel);
disp(['Using ResolutionLevel ' num2str(imsRes) ': ' char(ds)]);
disp(['  size [rows cols slices] = [' num2str(nY) ' ' num2str(nX) ' ' num2str(nZ) ']']);

%% ── CROP REGION OF INTEREST ──────────────────────────────────────────────────

if useFullExtent
    startz = 1;  stopz = nZ;
    miny   = 1;  maxy  = nY;
    minx   = 1;  maxx  = nX;
else
    startz = 2000;    stopz = 2200;
    miny   = 1;    maxy  = nY;
    minx   = 1;    maxx  = nX;
end

% Cropped extents
nXc = maxx - minx + 1;
nYc = maxy - miny + 1;
nZc = stopz - startz + 1;



%% ── DISK CACHE SETUP ─────────────────────────────────────────────────────────
diskCachePath = fullfile(outputpath, "volume_cache.h5");

tileXY    = 512;
zStep     = 256;   % number of Z slices to stream at once (tune to available RAM)
voxelBytes = 1;   % uint16
bytesNeeded = nXc * nYc * nZc * voxelBytes;

disp(['Streaming .ims ROI (' num2str(bytesNeeded/1e9,'%.1f') ' GB) to cache...'])

if exist(diskCachePath,'file'); delete(diskCachePath); end

%% ── WRITE BLOCKED HDF5 CACHE ─────────────────────────────────────────────────
bim = blockedImage(diskCachePath, [nYc, nXc, nZc], [tileXY, tileXY, zStep], ...
    zeros(1,'uint8'), "Adapter", images.blocked.H5Blocks, "Mode", "w");

for z0 = startz : zStep : stopz
    z1  = min(z0 + zStep - 1, stopz);
    nZslice = z1 - z0 + 1;

    % h5read expects [col row slice] (Fortran/HDF5 order) → permute to [row col slice]
    blk = h5read(imsfile, char(ds), [minx, miny, z0], [nXc, nYc, nZslice]);
    blk = permute(blk, [2 1 3]);

    if applyLUT
        blk = uint8(lut(double(blk) + 1));
    else
        blk = uint8(blk);
    end

    blockZ = (z0 - startz) / zStep + 1;

    for r0 = 1 : tileXY : nYc
        r1 = min(r0 + tileXY - 1, nYc);
        for c0 = 1 : tileXY : nXc
            c1 = min(c0 + tileXY - 1, nXc);
            setBlock(bim, ...
                [(r0-1)/tileXY + 1, (c0-1)/tileXY + 1, blockZ], ...
                blk(r0:r1, c0:c1, :));
        end
    end

    disp(['  slices ' num2str(z0) '-' num2str(z1) ' of ' num2str(stopz)]);
end

disp("Done writing disk cache.")

%% ── REOPEN READ-ONLY ─────────────────────────────────────────────────────────
% setBlock leaves the image in WRITE mode; reopen read-only.
bim = blockedImage(diskCachePath, "Adapter", images.blocked.H5Blocks, "Mode", "r");

%% ── BUILD MULTIRESOLUTION PYRAMID ───────────────────────────────────────────
dataPath = fullfile(outputpath, "mbim_multiresolution");

mbim = makeMultiLevel3D(bim, ...
    "OutputLocation", dataPath, ...
    "Scales",         [1 0.25], ...
    "Interpolation",  "nearest", ...
    "UseParallel",    true, ...
    "BlockSize",      [512 512 512]);

disp("Multiresolution volume written to: " + dataPath)
disp("Reload later with:  mbim = blockedImage('" + dataPath + "')")



function [nY, nX, nZ, ds] = imarisDims(imsfile, res, tp, ch)
    % Resolve the Imaris dataset path and its real (un-padded) extents.
    ds   = sprintf('/DataSet/ResolutionLevel %d/TimePoint %d/Channel %d/Data', res, tp, ch);
    chan = sprintf('/DataSet/ResolutionLevel %d/TimePoint %d/Channel %d', res, tp, ch);
    info = h5info(imsfile, ds);
    padded = info.Dataspace.Size;          % [Xpad Ypad Zpad] in file order
    try
        nX = attnum(h5readatt(imsfile, chan, 'ImageSizeX'));
        nY = attnum(h5readatt(imsfile, chan, 'ImageSizeY'));
        nZ = attnum(h5readatt(imsfile, chan, 'ImageSizeZ'));
        if any(isnan([nX nY nZ])); error('attr parse'); end
    catch
        % Fall back to the padded dataset size if attributes are missing
        nX = double(padded(1)); nY = double(padded(2)); nZ = double(padded(3));
    end
end

function v = attnum(raw)
    % Imaris stores size attributes as an ARRAY OF SINGLE CHARACTERS
    % (e.g. '7','5','9','4'). Flatten whatever h5readatt returns into one
    % scalar number.
    if isnumeric(raw)
        v = double(raw(1));
    elseif iscell(raw)
        v = str2double(strtrim(strjoin(cellfun(@char, raw(:)', 'UniformOutput', false), '')));
    else                                   % char array or string array
        v = str2double(strtrim(char(reshape(char(raw), 1, []))));
    end
end

function L = imarisResLevels(imsfile, tp, ch)
    % List available resolution levels and their (un-padded) sizes.
    % Returns rows of [level rows cols slices sizeGB], sorted by level.
    info = h5info(imsfile, '/DataSet');
    L = zeros(0,5);
    for g = 1:numel(info.Groups)
        tok = regexp(info.Groups(g).Name, 'ResolutionLevel (\d+)$', 'tokens', 'once');
        if isempty(tok); continue; end
        lvl = str2double(tok{1});
        try
            [ny, nx, nz] = imarisDims(imsfile, lvl, tp, ch);
            L(end+1,:) = [lvl, ny, nx, nz, ny*nx*nz*2/1e9]; %#ok<AGROW>
        catch
            % skip a level whose channel/timepoint is absent
        end
    end
    L = sortrows(L, 1);
end