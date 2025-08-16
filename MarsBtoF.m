clc; clear; close all;

%% Load stereo calibration
load('D:\Vision Research\CBoard\stereoParams.mat');
disp('✅ Stereo parameters loaded.');

%% Select video pair
cam1Video = 'D:\Vision Research\Normal Fly\Cam1\Mars\B to F\1 (1).mp4';
cam2Video = 'D:\Vision Research\Normal Fly\Cam2\Mars\B to F\1 (1).mp4';

vid1 = VideoReader(cam1Video);
vid2 = VideoReader(cam2Video);

nFrames = min(vid1.NumFrames, vid2.NumFrames);
points1 = zeros(nFrames, 2);
points2 = zeros(nFrames, 2);

%% Initialize background subtractors
fg1 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 30);
fg2 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 30);

% Pretrain background model
disp('📌 Pretraining background model...');
for i = 1:30
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));
    step(fg1, frame1);
    step(fg2, frame2);
end

%% Detect motion and extract centroids
disp('🎯 Detecting bird motion and extracting centroids...');
frameCount = 0;
for i = 1:nFrames
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));

    mask1 = step(fg1, frame1);
    mask2 = step(fg2, frame2);

    % Keep only the largest blob (likely the bird)
    mask1 = bwareafilt(mask1, 1);
    mask2 = bwareafilt(mask2, 1);

    props1 = regionprops(mask1, 'Centroid');
    props2 = regionprops(mask2, 'Centroid');

    if ~isempty(props1) && ~isempty(props2)
        frameCount = frameCount + 1;
        points1(frameCount, :) = props1(1).Centroid;
        points2(frameCount, :) = props2(1).Centroid;
    end
end

% Remove unused rows
points1 = points1(1:frameCount, :);
points2 = points2(1:frameCount, :);

%% Triangulate to 3D world points
worldPoints3D = triangulate(points1, points2, stereoParams);

%% Compute mean trajectory and confidence intervals
% Assuming Y is the axial position (e.g., Z coordinate) and X is horizontal (e.g., X coordinate)
yPositions = worldPoints3D(:, 3); % Relative axial position (Z)
xPositions = worldPoints3D(:, 1); % Horizontal position (X)

% Normalize or adjust Y positions to relative axial position (in meters, adjust scale as needed)
yRelative = yPositions / 1000; % Convert mm to m, adjust scale if necessary

% Bin data for mean and confidence interval
binEdges = linspace(min(yRelative), max(yRelative), 20); % 20 bins
[~, ~, binIdx] = histcounts(yRelative, binEdges);

meanX = zeros(length(binEdges)-1, 1);
stdX = zeros(length(binEdges)-1, 1);
for i = 1:length(binEdges)-1
    idx = (binIdx == i);
    if any(idx)
        meanX(i) = mean(xPositions(idx));
        stdX(i) = std(xPositions(idx));
    else
        meanX(i) = NaN;
        stdX(i) = NaN;
    end
end

% Remove NaN values for plotting
validIdx = ~isnan(meanX);
binCenters = binEdges(1:end-1) + mean(diff(binEdges))/2;
binCenters = binCenters(validIdx);
meanX = meanX(validIdx);
stdX = stdX(validIdx);
ciLower = meanX - stdX;
ciUpper = meanX + stdX;

%% Plot 2D trajectory with confidence intervals
figure;

% Plot mean with confidence interval
if ~isempty(binCenters)
    fill([binCenters, fliplr(binCenters)], [ciLower', fliplr(ciUpper')], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
    hold on;
    plot(binCenters, meanX, 'b-', 'LineWidth', 2, 'Color', '#1E90FF', 'Marker', 'o', 'MarkerSize', 5, 'MarkerEdgeColor', '#1E90FF', 'MarkerFaceColor', '#1E90FF');
end

% Labels and title
xlabel('Relative axial position (Y, m)', 'Color', 'k');
ylabel('Horizontal position (X, mm)', 'Color', 'k');
title('MarsBtoF', 'Color', 'k');

% White background and black axes
set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
set(gcf, 'Color', 'w');
grid on;

% Axis limits
xlim([min(yRelative) max(yRelative)]);
ylim([min(xPositions) max(xPositions)]);