// Objective-C facade over the C++ core. Swift can't call arbitrary C++ classes with
// std::function callbacks ergonomically, so this thin ObjC++ layer translates
// blocks <-> std::function and NSString <-> std::string. Shared by iOS and macOS.
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface SKRunConfig : NSObject
@property(nonatomic, copy) NSString* videoPath;
@property(nonatomic, copy) NSString* outputDir;
@property(nonatomic, copy) NSString* droneName;
@property(nonatomic, copy) NSString* flightLocation;
@property(nonatomic) double altitudeM;
@property(nonatomic) double fovRadians;
@property(nonatomic) double confidenceThreshold;
@property(nonatomic) NSInteger minFrames;
@property(nonatomic) BOOL exportSharkFrames;
@end

@interface SKTrackResult : NSObject
@property(nonatomic) NSInteger trackId;
@property(nonatomic) double lengthFt;
@property(nonatomic) double bestConfidence;
@property(nonatomic) double averageConfidence;
@property(nonatomic) NSInteger detections;
@property(nonatomic) NSInteger bestTimestampMs;
@property(nonatomic) BOOL significant;
@property(nonatomic, copy) NSString* framePath;
@property(nonatomic, copy) NSString* boundingBoxPath;
@property(nonatomic, copy, nullable) NSString* maskPath;
@property(nonatomic, copy, nullable) NSString* clipDir;
@end

@interface SKRunResult : NSObject
@property(nonatomic, copy) NSString* csvPath;
@property(nonatomic, copy) NSArray<SKTrackResult*>* tracks;
@property(nonatomic, copy) NSDictionary<NSString*, NSNumber*>* timingsMs;
@end

@interface SKVideoProbe : NSObject
@property(nonatomic, copy) NSString* path;
@property(nonatomic) BOOL ok;
@property(nonatomic) NSInteger width;
@property(nonatomic) NSInteger height;
@property(nonatomic) double fps;
@property(nonatomic) NSInteger frames;
@property(nonatomic, copy, nullable) NSString* error;
@end

typedef void (^SKProgressBlock)(int64_t sampled, int64_t current, int64_t total, NSInteger sharks,
                                NSString* status);
typedef void (^SKPreviewBlock)(CVPixelBufferRef frame);
typedef void (^SKLogBlock)(NSString* message);
/// Detections on the frame last handed to the preview block: flattened cx,cy,w,h,conf.
typedef void (^SKPreviewDetectionsBlock)(NSInteger frameWidth, NSInteger frameHeight,
                                         NSArray<NSNumber*>* boxes);

@interface SKEngine : NSObject
/// Native log lines (model load timings, pipeline progress). Called on the worker queue.
@property(nonatomic, copy, nullable) SKLogBlock log;

- (BOOL)loadDetector:(NSString*)detector
          samEncoder:(NSString*)encoder
          samDecoder:(NSString*)decoder
               error:(NSError**)error;

/// Opens the file with the platform decoder and reports its geometry. Never throws.
+ (SKVideoProbe*)probe:(NSString*)path;

/// Blocking: call from a background queue. Callbacks fire on that same queue.
- (nullable SKRunResult*)run:(SKRunConfig*)config
                    progress:(SKProgressBlock)progress
                     preview:(SKPreviewBlock)preview
                  detections:(SKPreviewDetectionsBlock)detections
                       error:(NSError**)error;

/// Decodes every frame of `path` into outDir/frame_NNNN.jpg (<= maxW x maxH). Blocking.
/// Returns the number of frames written, or -1 with `error` set.
+ (NSInteger)extractClipFrames:(NSString*)path
                        outDir:(NSString*)outDir
                      maxWidth:(NSInteger)maxW
                     maxHeight:(NSInteger)maxH
                         error:(NSError**)error;

- (void)cancel;
@end

NS_ASSUME_NONNULL_END
