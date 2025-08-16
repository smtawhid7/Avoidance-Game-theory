clc; clear; close all;

%% Load stereo calibration
load('D:\Vision Research\CBoard\stereoParams.mat');
disp('✅ Stereo parameters loaded.');

%% Select video pair
cam1Video = 'D:\Vision Research\Normal Fly\Cam1\Saturn+venus+Mars\F to B\1 (1).mp4';
cam2Video = 'D:\Vision Research\Normal Fly\Cam2\Saturn+venus+Mars\F to B\1 (1).mp4';

vid1 = VideoReader(cam1Video);
vid2 = VideoReader(cam2Video);

nFrames = min(vid1.NumFrames, vid2.NumFrames);

%% Initialize background subtractors
fg1 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 50, 'MinimumBackgroundRatio', 0.7);
fg2 = vision.ForegroundDetector('NumGaussians', 3, 'NumTrainingFrames', 50, 'MinimumBackgroundRatio', 0.7);

% Pretrain background model
disp('📌 Pretraining background model...');
for i = 1:50
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));
    step(fg1, frame1);
    step(fg2, frame2);
end

%% Initialize point storage
points1_bird1 = [];
points2_bird1 = [];
points1_bird2 = [];
points2_bird2 = [];
points1_bird3 = [];
points2_bird3 = [];

%% Morphological operations for cleaner masks
se = strel('disk', 3); % Structuring element for morphological operations

%% Detect motion and extract centroids
disp('🎯 Detecting three bird motions and extracting centroids...');
for i = 1:nFrames
    frame1 = rgb2gray(read(vid1, i));
    frame2 = rgb2gray(read(vid2, i));

    mask1 = step(fg1, frame1);
    mask2 = step(fg2, frame2);

    % Clean up masks with morphological operations
    mask1 = imopen(mask1, se); % Remove small noise
    mask1 = imclose(mask1, se); % Close small gaps
    mask2 = imopen(mask2, se);
    mask2 = imclose(mask2, se);

    % Keep top 3 largest blobs (3 birds)
    mask1 = bwareafilt(mask1, 3);
    mask2 = bwareafilt(mask2, 3);

    props1 = regionprops(mask1, 'Centroid', 'Area');
    props2 = regionprops(mask2, 'Centroid', 'Area');

    % Debugging output
    if length(props1) < 3 || length(props2) < 3
        fprintf('Frame %d: Detected %d blobs in cam1, %d blobs in cam2\n', i, length(props1), length(props2));
        continue; % Skip frames with insufficient blobs
    end

    % Sort by X coordinate to maintain consistent order
    centroids1 = sortrows(reshape([props1.Centroid], 2, length(props1))');
    centroids2 = sortrows(reshape([props2.Centroid], 2, length(props2))');

    % Append points for each bird
    points1_bird1(end+1, :) = centroids1(1, :);
    points2_bird1(end+1, :) = centroids2(1, :);
    points1_bird2(end+1, :) = centroids1(2, :);
    points2_bird2(end+1, :) = centroids2(2, :);
    points1_bird3(end+1, :) = centroids1(3, :);
    points2_bird3(end+1, :) = centroids2(3, :);
end

%% Check if points were collected
if isempty(points1_bird2) || isempty(points2_bird2)
    warning('No points detected for Bird 2. Check video input or detection parameters.');
    return;
end

%% Triangulate to 3D world points
world3D_bird1 = triangulate(points1_bird1, points2_bird1, stereoParams);
world3D_bird2 = triangulate(points1_bird2, points2_bird2, stereoParams);
world3D_bird3 = triangulate(points1_bird3, points2_bird3, stereoParams);

%% Plot 3D trajectory of three birds
figure;

plot3(world3D_bird1(:,2), world3D_bird1(:,1), world3D_bird1(:,3), 'b-', 'LineWidth', 2); hold on;
plot3(world3D_bird2(:,2), world3D_bird2(:,1), world3D_bird2(:,3), 'r-', 'LineWidth', 2);
plot3(world3D_bird3(:,2), world3D_bird3(:,1), world3D_bird3(:,3), 'g-', 'LineWidth', 2);

xlabel('Y (mm)', 'Color', 'k');
ylabel('X (mm)', 'Color', 'k');
zlabel('Z (mm)', 'Color', 'k');
title('🌀 3D Trajectories of Three Birds (Tunnel View)', 'Color', 'k');

set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'ZColor', 'k');
set(gcf, 'Color', 'w');
grid on;

legend('Bird 1', 'Bird 2', 'Bird 3', 'TextColor', 'white');

view([0 0]);              
camorbit(45, 10);         
daspect([1 1 4]);         

xlim([min([world3D_bird1(:,2); world3D_bird2(:,2); world3D_bird3(:,2)]), max([world3D_bird1(:,2); world3D_bird2(:,2); world3D_bird3(:,2)])]);
ylim([min([world3D_bird1(:,1); world3D_bird2(:,1); world3D_bird3(:,1)]), max([world3D_bird1(:,1); world3D_bird2(:,1); world3D_bird3(:,1)])]);
zlim([min([world3D_bird1(:,3); world3D_bird2(:,3); world3D_bird3(:,3)]), max([world3D_bird1(:,3); world3D_bird2(:,3); world3D_bird3(:,3)])]);