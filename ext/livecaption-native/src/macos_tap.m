#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#include <stdint.h>
#include <stdlib.h>

typedef void (*lc_audio_callback_t)(const float* samples, uint32_t frame_count, uint32_t channels, void* user_data);

typedef struct {
    AudioObjectID tap_id;
    AudioObjectID agg_device_id;
    AudioDeviceIOProcID io_proc_id;
    lc_audio_callback_t callback;
    void* user_data;
} LcMacOsTapHandle;

static OSStatus lc_io_proc(
    AudioObjectID inDevice,
    const AudioTimeStamp* inNow,
    const AudioBufferList* inInputData,
    const AudioTimeStamp* inInputTime,
    AudioBufferList* outOutputData,
    const AudioTimeStamp* inOutputTime,
    void* inClientData
) {
    (void)inDevice;
    (void)inNow;
    (void)inInputTime;
    (void)outOutputData;
    (void)inOutputTime;

    LcMacOsTapHandle* h = (LcMacOsTapHandle*)inClientData;
    if (!h || !h->callback || !inInputData || inInputData->mNumberBuffers == 0) {
        return noErr;
    }

    const AudioBuffer* buf = &inInputData->mBuffers[0];
    if (!buf->mData || buf->mDataByteSize == 0) {
        return noErr;
    }

    uint32_t channels = buf->mNumberChannels > 0 ? buf->mNumberChannels : 1;
    uint32_t total_floats = buf->mDataByteSize / (uint32_t)sizeof(float);
    uint32_t frames = total_floats / channels;
    if (frames > 0) {
        h->callback((const float*)buf->mData, frames, channels, h->user_data);
    }
    return noErr;
}

void* lc_macos_tap_start(
    lc_audio_callback_t callback,
    void* user_data,
    uint32_t* out_sample_rate,
    int32_t* out_status
) {
    @autoreleasepool {
        if (out_status) *out_status = 0;
        if (out_sample_rate) *out_sample_rate = 48000;

        if (@available(macOS 14.2, *)) {
            CATapDescription* tapDesc = [[CATapDescription alloc] initMonoGlobalTapButExcludeProcesses:@[]];
            NSUUID* tapUUID = [NSUUID UUID];
            tapDesc.UUID = tapUUID;
            tapDesc.name = @"LiveCaption System Audio Tap";
            tapDesc.privateTap = YES;
            tapDesc.muteBehavior = CATapUnmuted;

            AudioObjectID tapID = kAudioObjectUnknown;
            OSStatus st = AudioHardwareCreateProcessTap(tapDesc, &tapID);
            if (st != noErr || tapID == kAudioObjectUnknown) {
                if (out_status) *out_status = (int32_t)st;
                return NULL;
            }

            NSString* aggUID = [[NSUUID UUID] UUIDString];
            NSMutableDictionary* aggDesc = [NSMutableDictionary dictionary];
            aggDesc[@kAudioAggregateDeviceNameKey] = @"LiveCaption System Audio Aggregate";
            aggDesc[@kAudioAggregateDeviceUIDKey] = aggUID;
            aggDesc[@kAudioAggregateDeviceIsPrivateKey] = @YES;
            aggDesc[@kAudioAggregateDeviceIsStackedKey] = @NO;
            aggDesc[@kAudioAggregateDeviceTapAutoStartKey] = @YES;
            aggDesc[@kAudioAggregateDeviceTapListKey] = @[
                @{
                    @kAudioSubTapUIDKey: [tapUUID UUIDString],
                    @kAudioSubTapDriftCompensationKey: @YES,
                }
            ];

            // 建立純 Tap 聚合裝置（不混入實體輸入麥克風 subdevice），確保 mBuffers[0] 專一對應系統／Chrome 音訊
            AudioObjectID aggDeviceID = kAudioObjectUnknown;
            st = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)aggDesc, &aggDeviceID);
            if (st != noErr || aggDeviceID == kAudioObjectUnknown) {
                AudioHardwareDestroyProcessTap(tapID);
                if (out_status) *out_status = (int32_t)st;
                return NULL;
            }

            Float64 nominalRate = 48000.0;
            UInt32 rateSize = sizeof(nominalRate);
            AudioObjectPropertyAddress rateAddr = {
                kAudioDevicePropertyNominalSampleRate,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain
            };
            if (AudioObjectGetPropertyData(aggDeviceID, &rateAddr, 0, NULL, &rateSize, &nominalRate) == noErr && nominalRate > 0) {
                if (out_sample_rate) *out_sample_rate = (uint32_t)nominalRate;
            }

            LcMacOsTapHandle* handle = (LcMacOsTapHandle*)calloc(1, sizeof(LcMacOsTapHandle));
            if (!handle) {
                AudioHardwareDestroyAggregateDevice(aggDeviceID);
                AudioHardwareDestroyProcessTap(tapID);
                if (out_status) *out_status = -108;
                return NULL;
            }
            handle->tap_id = tapID;
            handle->agg_device_id = aggDeviceID;
            handle->callback = callback;
            handle->user_data = user_data;

            st = AudioDeviceCreateIOProcID(aggDeviceID, lc_io_proc, handle, &handle->io_proc_id);
            if (st != noErr) {
                free(handle);
                AudioHardwareDestroyAggregateDevice(aggDeviceID);
                AudioHardwareDestroyProcessTap(tapID);
                if (out_status) *out_status = (int32_t)st;
                return NULL;
            }

            st = AudioDeviceStart(aggDeviceID, handle->io_proc_id);
            if (st != noErr) {
                AudioDeviceDestroyIOProcID(aggDeviceID, handle->io_proc_id);
                free(handle);
                AudioHardwareDestroyAggregateDevice(aggDeviceID);
                AudioHardwareDestroyProcessTap(tapID);
                if (out_status) *out_status = (int32_t)st;
                return NULL;
            }

            return (void*)handle;
        } else {
            if (out_status) *out_status = -4; // unimpErr (< macOS 14.2)
            return NULL;
        }
    }
}

void lc_macos_tap_stop(void* raw_handle) {
    if (!raw_handle) return;
    LcMacOsTapHandle* handle = (LcMacOsTapHandle*)raw_handle;
    if (handle->agg_device_id != kAudioObjectUnknown && handle->io_proc_id != NULL) {
        AudioDeviceStop(handle->agg_device_id, handle->io_proc_id);
        AudioDeviceDestroyIOProcID(handle->agg_device_id, handle->io_proc_id);
    }
    if (handle->agg_device_id != kAudioObjectUnknown) {
        AudioHardwareDestroyAggregateDevice(handle->agg_device_id);
    }
    if (handle->tap_id != kAudioObjectUnknown) {
        if (@available(macOS 14.2, *)) {
            AudioHardwareDestroyProcessTap(handle->tap_id);
        }
    }
    free(handle);
}

typedef void (*lc_device_visitor_t)(
    const char* name,
    uint32_t sample_rate,
    uint16_t channels,
    uint8_t is_default,
    void* user_data
);

// 直接以唯讀 CoreAudio HAL 查詢輸入裝置清單，完全不建立 AUHAL AudioUnit，
// 避免 cpal 0.15 逐一試探所有虛擬／藍牙／Continuity 裝置時在 AudioUnitSetProperty 永久卡死。
void lc_macos_list_input_devices(lc_device_visitor_t visitor, void* user_data) {
    if (!visitor) return;
    @autoreleasepool {
        AudioObjectPropertyAddress defaultAddr = {
            kAudioHardwarePropertyDefaultInputDevice,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        AudioDeviceID defaultID = kAudioObjectUnknown;
        UInt32 defSize = sizeof(defaultID);
        AudioObjectGetPropertyData(kAudioObjectSystemObject, &defaultAddr, 0, NULL, &defSize, &defaultID);

        AudioObjectPropertyAddress devicesAddr = {
            kAudioHardwarePropertyDevices,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain
        };
        UInt32 dataSize = 0;
        if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &devicesAddr, 0, NULL, &dataSize) != noErr || dataSize == 0) {
            return;
        }

        UInt32 count = dataSize / (UInt32)sizeof(AudioDeviceID);
        AudioDeviceID* ids = (AudioDeviceID*)calloc(count, sizeof(AudioDeviceID));
        if (!ids) return;

        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &devicesAddr, 0, NULL, &dataSize, ids) != noErr) {
            free(ids);
            return;
        }

        for (UInt32 i = 0; i < count; i++) {
            AudioDeviceID devID = ids[i];

            AudioObjectPropertyAddress streamCfgAddr = {
                kAudioDevicePropertyStreamConfiguration,
                kAudioDevicePropertyScopeInput,
                kAudioObjectPropertyElementMain
            };
            UInt32 cfgSize = 0;
            if (AudioObjectGetPropertyDataSize(devID, &streamCfgAddr, 0, NULL, &cfgSize) != noErr || cfgSize == 0) {
                continue;
            }
            AudioBufferList* bufList = (AudioBufferList*)malloc(cfgSize);
            if (!bufList) continue;

            UInt32 totalInputChannels = 0;
            if (AudioObjectGetPropertyData(devID, &streamCfgAddr, 0, NULL, &cfgSize, bufList) == noErr) {
                for (UInt32 b = 0; b < bufList->mNumberBuffers; b++) {
                    totalInputChannels += bufList->mBuffers[b].mNumberChannels;
                }
            }
            free(bufList);

            if (totalInputChannels == 0) {
                continue;
            }

            AudioObjectPropertyAddress nameAddr = {
                kAudioObjectPropertyName,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain
            };
            CFStringRef cfName = NULL;
            UInt32 nameSize = sizeof(cfName);
            char nameBuf[512] = {0};
            if (AudioObjectGetPropertyData(devID, &nameAddr, 0, NULL, &nameSize, &cfName) == noErr && cfName != NULL) {
                CFStringGetCString(cfName, nameBuf, sizeof(nameBuf), kCFStringEncodingUTF8);
                CFRelease(cfName);
            }
            if (nameBuf[0] == '\0') {
                snprintf(nameBuf, sizeof(nameBuf), "Audio Input #%u", i + 1);
            }

            Float64 nominalRate = 48000.0;
            UInt32 rateSize = sizeof(nominalRate);
            AudioObjectPropertyAddress rateAddr = {
                kAudioDevicePropertyNominalSampleRate,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain
            };
            if (AudioObjectGetPropertyData(devID, &rateAddr, 0, NULL, &rateSize, &nominalRate) != noErr || nominalRate <= 0.0) {
                nominalRate = 48000.0;
            }

            uint8_t isDef = (devID == defaultID) ? 1 : 0;
            visitor(nameBuf, (uint32_t)nominalRate, (uint16_t)totalInputChannels, isDef, user_data);
        }

        free(ids);
    }
}
