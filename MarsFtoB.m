clc; clear; close all;

%% === Load stereo calibration parameters ===
load('D:\Vision Research\CBoard\stereoParams.mat');
disp('✅ Stereo parameters loaded.');

%% === Select video pair ===
cam1Video = 'D:\Mars\cam1\1 (1).mp4';
cam2Video = 'D:\Mars\cam2\1 (1).mp4';

vid1 = VideoReader(cam1Video);
vid2 = VideoReader(cam2Video);

%% === Settings ===
numManualFrames = 5; % মোট কয়টা ফ্রেমে ম্যানুয়ালি সিলেক্ট করবে
totalFrames = min(floor(vid1.Duration * vid1.FrameRate), ...
                  floor(vid2.Duration * vid2.FrameRate));

frameIdxList = round(linspace(1, totalFrames, numManualFrames));

points1 = nan(totalFrames, 2);
points2 = nan(totalFrames, 2);
worldPoints = nan(totalFrames, 3);

%% === Manual annotation for selected frames ===
for i = 1:numel(frameIdxList)
    frameNum = frameIdxList(i);
    vid1.CurrentTime = (frameNum-1)/vid1.FrameRate;
    vid2.CurrentTime = (frameNum-1)/vid2.FrameRate;
    
    img1 = readFrame(vid1);
    img2 = readFrame(vid2);
    
    figure(1); clf;
    subplot(1,2,1); imshow(img1); title(sprintf('Cam 1 - Frame %d', frameNum));
    subplot(1,2,2); imshow(img2); title(sprintf('Cam 2 - Frame %d', frameNum));
    
    % Cam 1 point
    subplot(1,2,1);
    [x1, y1] = ginput(1);
    hold on; plot(x1, y1, 'ro', 'MarkerSize', 8, 'LineWidth', 2);
    
    % Cam 2 point
    subplot(1,2,2);
    [x2, y2] = ginput(1);
    hold on; plot(x2, y2, 'go', 'MarkerSize', 8, 'LineWidth', 2);
    
    points1(frameNum,:) = [x1, y1];
    points2(frameNum,:) = [x2, y2];
    
    wp = triangulate([x1, y1], [x2, y2], stereoParams);
    worldPoints(frameNum,:) = wp;
end

%% === Interpolation to fill missing frames ===
disp('🔄 Interpolating missing frames...');
for dim = 1:3
    validIdx = find(~isnan(worldPoints(:,dim)));
    worldPoints(:,dim) = interp1(validIdx, worldPoints(validIdx,dim), 1:totalFrames, 'pchip');
end

%% === Kalman filter smoothing ===
disp('🔄 Applying Kalman smoothing...');
dt = 1/vid1.FrameRate;
smoothKalman = @(data) kalman1D(data, dt);

Xf = smoothKalman(worldPoints(:,1));
Yf = smoothKalman(worldPoints(:,2));
Zf = smoothKalman(worldPoints(:,3));

%% === Velocity & Acceleration Calculation ===
Vx = gradient(Xf, dt);
Vy = gradient(Yf, dt);
Vz = gradient(Zf, dt);
Speed = sqrt(Vx.^2 + Vy.^2 + Vz.^2);

Ax = gradient(Vx, dt);
Ay = gradient(Vy, dt);
Az = gradient(Vz, dt);
Accel = sqrt(Ax.^2 + Ay.^2 + Az.^2);

%% === Final 3D Smoothed Trajectory ===
figure(2);
plot3(Xf, Yf, Zf, '-', 'LineWidth', 2);
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
grid on; axis equal;
title('3D Bird Trajectory - Smoothed from Sparse Manual Points');
view(3);

%% === Velocity Plot ===
figure(3);
plot((1:totalFrames)*dt, Speed, 'LineWidth', 2);
xlabel('Time (s)'); ylabel('Speed (m/s)');
grid on; title('Bird Speed vs Time');

%% === Acceleration Plot ===
figure(4);
plot((1:totalFrames)*dt, Accel, 'LineWidth', 2);
xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
grid on; title('Bird Acceleration vs Time');

%% === Save results ===
save('trajectory_sparse_smoothed.mat', 'Xf', 'Yf', 'Zf', 'Speed', 'Accel', 'points1', 'points2', 'frameIdxList', 'dt');
disp('💾 Saved: trajectory_sparse_smoothed.mat');

%% === Helper: 1D Kalman filter ===
function output = kalman1D(data, dt)
    n = length(data);
    output = zeros(size(data));
    x = data(1);
    v = 0;
    
    P = eye(2);
    Q = [0.01 0; 0 0.01];
    R = 0.05;
    
    A = [1 dt; 0 1];
    H = [1 0];
    
    for i = 1:n
        % Prediction
        xhat = A * [x; v];
        P = A * P * A' + Q;
        
        % Update
        K = P * H' / (H * P * H' + R);
        z = data(i);
        xhat = xhat + K * (z - H * xhat);
        P = (eye(2) - K * H) * P;
        
        x = xhat(1);
        v = xhat(2);
        output(i) = x;
    end
end
