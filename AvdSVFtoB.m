clc; clear; close all;

%% ----------------- USER PARAMETERS -----------------
stereoPath   = 'D:\Vision Research\CBoard\stereoParams.mat';
cam1Video    = 'E:\New folder\c1\1 (3).mp4';
cam2Video    = 'E:\New folder\c2\1 (3).mp4';
outputMat    = 'two_birds_avoidance_trajectory_auto.mat';

upsampleFactor   = 20;    % Spline upsample factor for smoothness
applySavGolay    = true;  % Apply Savitzky-Golay filter
sgolayWindow     = 15;    % Window size (odd number)
sgolayOrder      = 3;

%% ----------------- Load stereo params & videos -----------------
if exist(stereoPath,'file') ~= 2
    error('stereoParams file not found. Set stereoPath correctly.');
end
S = load(stereoPath);
disp('Loaded variables from stereoParams.mat:');
disp(fieldnames(S));
if isempty(fieldnames(S))
    error('No variables found in the .mat file.');
end
fn = fieldnames(S);
stereoParams = S.(fn{1});
disp(['Using variable: ' fn{1} ' as stereoParams.']);

vidL = VideoReader(cam1Video);
vidR = VideoReader(cam2Video);

vidWidth = vidL.Width;
vidHeight = vidL.Height;
if isfield(stereoParams, 'CameraParameters1') && isfield(stereoParams.CameraParameters1, 'ImageSize')
    if vidWidth ~= stereoParams.CameraParameters1.ImageSize(1) || vidHeight ~= stereoParams.CameraParameters1.ImageSize(2)
        warning('Video resolution (%dx%d) does not match calibration resolution (%dx%d). Results may be inaccurate.', ...
            vidWidth, vidHeight, stereoParams.CameraParameters1.ImageSize(1), stereoParams.CameraParameters1.ImageSize(2));
    end
else
    warning('stereoParams lacks CameraParameters1.ImageSize. Resolution check skipped.');
end

fps = min(vidL.FrameRate, vidR.FrameRate);

% Use NumFrames if available, otherwise estimate:
if isprop(vidL, 'NumFrames') && isprop(vidR, 'NumFrames')
    totalFrames = min(vidL.NumFrames, vidR.NumFrames);
else
    totalFrames = min(floor(vidL.Duration * fps), floor(vidR.Duration * fps));
end
fprintf('Total frames (min of both videos): %d\n', totalFrames);

%% ----------------- Automatic detection setup -----------------
numBgFrames = 30;
bgModelL = zeros(vidHeight, vidWidth, 'double');
bgModelR = zeros(vidHeight, vidWidth, 'double');

% Background averaging using direct frame reading
for i = 1:numBgFrames
    frameL = rgb2gray(read(vidL, i));
    frameR = rgb2gray(read(vidR, i));
    bgModelL = bgModelL + double(frameL);
    bgModelR = bgModelR + double(frameR);
end
bgModelL = uint8(bgModelL / numBgFrames);
bgModelR = uint8(bgModelR / numBgFrames);

imagePointsL_b1 = nan(totalFrames, 2);
imagePointsR_b1 = nan(totalFrames, 2);
imagePointsL_b2 = nan(totalFrames, 2);
imagePointsR_b2 = nan(totalFrames, 2);

worldPts_b1 = nan(totalFrames, 3);
worldPts_b2 = nan(totalFrames, 3);

%% ----------------- Automatic detection loop -----------------
hFig = figure('Name','Automatic Detection','NumberTitle','off','Units','normalized','Position',[0.05 0.1 0.9 0.7]);

for fnum = 1:totalFrames
    frameL = rgb2gray(read(vidL, fnum));
    frameR = rgb2gray(read(vidR, fnum));
    
    diffL = abs(double(frameL) - double(bgModelL));
    diffR = abs(double(frameR) - double(bgModelR));
    threshL = imbinarize(diffL, 'adaptive');
    threshR = imbinarize(diffR, 'adaptive');
    
    ccL = bwconncomp(threshL);
    ccR = bwconncomp(threshR);
    
    labeledL = labelmatrix(ccL);
    labeledR = labelmatrix(ccR);
    
    if ccL.NumObjects >= 2 && ccR.NumObjects >= 2
        statsL = regionprops(labeledL, 'Centroid', 'Area');
        statsR = regionprops(labeledR, 'Centroid', 'Area');
        
        [~, idxL] = sort([statsL.Area], 'descend');
        [~, idxR] = sort([statsR.Area], 'descend');
        
        if numel(idxL) >= 2 && numel(idxR) >= 2
            imagePointsL_b1(fnum,:) = statsL(idxL(1)).Centroid;
            imagePointsL_b2(fnum,:) = statsL(idxL(2)).Centroid;
            imagePointsR_b1(fnum,:) = statsR(idxR(1)).Centroid;
            imagePointsR_b2(fnum,:) = statsR(idxR(2)).Centroid;
            
            try
                wp1 = triangulate(imagePointsL_b1(fnum,:), imagePointsR_b1(fnum,:), stereoParams);
                wp2 = triangulate(imagePointsL_b2(fnum,:), imagePointsR_b2(fnum,:), stereoParams);
                worldPts_b1(fnum,:) = wp1;
                worldPts_b2(fnum,:) = wp2;
            catch ME
                warning('Triangulate failed at frame %d: %s', fnum, ME.message);
                worldPts_b1(fnum,:) = [NaN NaN NaN];
                worldPts_b2(fnum,:) = [NaN NaN NaN];
            end
        end
    end
    
    clf(hFig);
    subplot(1,2,1); imshow(threshL); title(sprintf('Left - Frame %d', fnum));
    if ~isnan(imagePointsL_b1(fnum,1)), hold on; plot(imagePointsL_b1(fnum,1), imagePointsL_b1(fnum,2), 'ro'); end
    if ~isnan(imagePointsL_b2(fnum,1)), hold on; plot(imagePointsL_b2(fnum,1), imagePointsL_b2(fnum,2), 'bo'); end
    subplot(1,2,2); imshow(threshR); title(sprintf('Right - Frame %d', fnum));
    if ~isnan(imagePointsR_b1(fnum,1)), hold on; plot(imagePointsR_b1(fnum,1), imagePointsR_b1(fnum,2), 'ro'); end
    if ~isnan(imagePointsR_b2(fnum,1)), hold on; plot(imagePointsR_b2(fnum,1), imagePointsR_b2(fnum,2), 'bo'); end
    drawnow;
end
close(hFig);

%% ----------------- Determine last valid frame -----------------
lastValidFrame_b1 = find(~all(isnan(worldPts_b1), 2), 1, 'last');
lastValidFrame_b2 = find(~all(isnan(worldPts_b2), 2), 1, 'last');
lastValidFrame = min([lastValidFrame_b1, lastValidFrame_b2, totalFrames]);
if isempty(lastValidFrame) || lastValidFrame < 1
    error('No valid 3D points found. Check detection or stereoParams.');
end
fprintf('Last valid frame for trajectory: %d\n', lastValidFrame);

%% ----------------- Interpolate missing frames using pchip -----------------
disp('🔄 Interpolating sparse 3D points to fill frames...');
t_all = (1:lastValidFrame)';

worldPts_b1_interp = nan(lastValidFrame, 3);
worldPts_b2_interp = nan(lastValidFrame, 3);

for d = 1:3
    known_b1 = ~isnan(worldPts_b1(1:lastValidFrame,d));
    if sum(known_b1) < 2
        warning('Not enough detected points for Bird1 dimension %d. Using NaN.', d);
    else
        xi = find(known_b1);
        yi = worldPts_b1(xi,d);
        worldPts_b1_interp(:,d) = interp1(xi, yi, t_all, 'pchip');
    end
    
    known_b2 = ~isnan(worldPts_b2(1:lastValidFrame,d));
    if sum(known_b2) < 2
        warning('Not enough detected points for Bird2 dimension %d. Using NaN.', d);
    else
        xi = find(known_b2);
        yi = worldPts_b2(xi,d);
        worldPts_b2_interp(:,d) = interp1(xi, yi, t_all, 'pchip');
    end
end

%% ----------------- 3D Kalman smoothing -----------------
disp('🔄 Applying 3D Kalman filter (constant velocity)...');
dt = 1 / fps;
N = lastValidFrame;

A = [eye(3), dt*eye(3); zeros(3), eye(3)];
H = [eye(3), zeros(3)];

posVar = 1e-3; velVar = 1e-2;
Q = diag([posVar posVar posVar velVar velVar velVar]);
R = 1e-2 * eye(3);
P0 = eye(6) * 1e-1;

runKF = @(W) runKalman3D(W(1:N,:), A, H, Q, R, P0);

Xkf_b1 = runKF(worldPts_b1_interp);
Xkf_b2 = runKF(worldPts_b2_interp);

%% ----------------- Optional Savitzky-Golay smoothing -----------------
if applySavGolay
    try
        if mod(sgolayWindow,2)==0, sgolayWindow = sgolayWindow+1; end
        Xsg_b1 = Xkf_b1;
        Xsg_b2 = Xkf_b2;
        for d=1:3
            Xsg_b1(:,d) = sgolayfilt(Xkf_b1(:,d), sgolayOrder, sgolayWindow);
            Xsg_b2(:,d) = sgolayfilt(Xkf_b2(:,d), sgolayOrder, sgolayWindow);
        end
    catch
        warning('sgolayfilt failed or unavailable. Using KF output.');
        Xsg_b1 = Xkf_b1;
        Xsg_b2 = Xkf_b2;
    end
else
    Xsg_b1 = Xkf_b1;
    Xsg_b2 = Xkf_b2;
end

%% ----------------- Spline upsample for high-res smooth curve -----------------
disp('🔄 Spline interpolation for high-res smooth curve...');
t_fine = linspace(1, N, N * upsampleFactor);

Xs_b1 = spline(t_all, Xsg_b1(:,1), t_fine);
Ys_b1 = spline(t_all, Xsg_b1(:,2), t_fine);
Zs_b1 = spline(t_all, Xsg_b1(:,3), t_fine);

Xs_b2 = spline(t_all, Xsg_b2(:,1), t_fine);
Ys_b2 = spline(t_all, Xsg_b2(:,2), t_fine);
Zs_b2 = spline(t_all, Xsg_b2(:,3), t_fine);

%% ----------------- Plot avoidance trajectories -----------------
figure('Name','Bird Collision Avoidance Trajectories','NumberTitle','off','Units','normalized','Position',[0.1 0.1 0.7 0.7]);

plot3(Xs_b1, Ys_b1, Zs_b1, 'r--', 'LineWidth', 1.0, ...
    'Marker', '.', 'MarkerSize', 8); hold on;
plot3(Xs_b2, Ys_b2, Zs_b2, 'b--', 'LineWidth', 1.0, ...
    'Marker', '.', 'MarkerSize', 8);

grid on; axis equal;
xlabel('x-Location (mm)'); ylabel('y-Location (mm)'); zlabel('z-Location (mm)');
legend('Bird 1 Trajectory', 'Bird 2 Trajectory', 'Location', 'best');
title('Bird Mid-Air Collision Avoidance Trajectories');

allX = [Xs_b1 Xs_b2]; allY = [Ys_b1 Ys_b2]; allZ = [Zs_b1 Zs_b2];
xlim([min(allX) - 10, max(allX) + 10]);
ylim([min(allY) - 10, max(allY) + 10]);
zlim([min(allZ) - 10, max(allZ) + 10]);
view(30, 20);

%% ----------------- Simple avoidance detection -----------------
dist = sqrt((Xs_b1 - Xs_b2).^2 + (Ys_b1 - Ys_b2).^2 + (Zs_b1 - Zs_b2).^2);
[minDist, minIdx] = min(dist);
fprintf('Minimum distance between birds: %.2f mm at frame index %d\n', minDist, minIdx);

if minIdx < numel(dist) && mean(diff(dist(minIdx:end))) > 0
    disp('Possible avoidance behavior detected: Distance increases after minimum.');
else
    disp('No clear avoidance behavior detected. Check trajectories.');
end

%% ----------------- Save results -----------------
result.raw.imagePointsL_b1 = imagePointsL_b1;
result.raw.imagePointsR_b1 = imagePointsR_b1;
result.raw.imagePointsL_b2 = imagePointsL_b2;
result.raw.imagePointsR_b2 = imagePointsR_b2;
result.sparse.worldPts_b1 = worldPts_b1;
result.sparse.worldPts_b2 = worldPts_b2;
result.interp.worldPts_b1 = worldPts_b1_interp;
result.interp.worldPts_b2 = worldPts_b2_interp;
result.kf.Xkf_b1 = Xkf_b1;
result.kf.Xkf_b2 = Xkf_b2;
result.sg.Xsg_b1 = Xsg_b1;
result.sg.Xsg_b2 = Xsg_b2;
result.final.Xs_b1 = Xs_b1; result.final.Ys_b1 = Ys_b1; result.final.Zs_b1 = Zs_b1;
result.final.Xs_b2 = Xs_b2; result.final.Ys_b2 = Ys_b2; result.final.Zs_b2 = Zs_b2;
result.meta.lastValidFrame = lastValidFrame;
result.meta.dt = dt; result.meta.dt_fine = t_fine;
result.avoidance.minDistance = minDist;
result.avoidance.minDistanceFrame = minIdx;

save(outputMat, 'result');
fprintf('✅ Saved results to %s\n', outputMat);

disp('All done. Review plot and adjust if needed.');

%% ----------------- Helper function -----------------
function Xkf = runKalman3D(W, A, H, Q, R, P0)
    N = size(W,1);
    Xkf = nan(N,3);
    P = P0;
    xhat = zeros(6,1);
    
    firstValid = find(~any(isnan(W),2),1,'first');
    if isempty(firstValid)
        warning('No valid measurements to initialize KF.');
        return;
    end
    
    xhat(1:3) = W(firstValid,:)';
    xhat(4:6) = 0;
    
    for k = 1:N
        xhat = A * xhat;
        P = A * P * A' + Q;
        z = W(k,:)';
        if ~any(isnan(z))
            K = (P * H') / (H * P * H' + R);
            xhat = xhat + K * (z - H * xhat);
            P = (eye(6) - K*H) * P;
        end
        Xkf(k,:) = xhat(1:3)';
    end
end
