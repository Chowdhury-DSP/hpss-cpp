#pragma once

#include <complex>

#include "util/memory_arena.hpp"

/**
 * Harmonic/Percussive Source Separation (HPSS), based on
 * "Harmonic/Percussive Separation Using Median Filtering", by Derry Fitzgerald, published at DAFx10.
 * (https://arrow.tudublin.ie/cgi/viewcontent.cgi?article=1078&context=argcon)
 *
 * There are two APIs that a user can use for processing data, the "Simple" API,
 * and the "Complete" API. The initialization/de-initialization methods
 * are shared by both APIs. The Simple API only contains one method: `process_window()`.
 * All other methods are part of the Complete API, starting with `push_new_window()`.
 */
namespace hpss
{
/**
 * HPSS Parameters
 * Many of these parameters are common for frequency-domain signal processing.
 * Please refer to the reference paper for more information about the kernel
 * size and mask power.
 */
struct Params
{
    int window_size = 1 << 11; // integer power of 2
    int hop_factor = 2; // integer power of 2, that divides the window size evenly (usually 1, 2, or 4)
    int zero_pad = 2; // integer power of 2
    int harmonic_kernel_size = 17; // frames in the harmonic (time) median, must be odd
    int percussive_kernel_size = 17; // bins in the percussive (frequency) median, must be odd
    int mask_power = 2; // [0, 16] (usually either one or two)
};

/** HPSS computation state and pre-computed data. */
struct HPSS_Processor
{
    Memory_Arena* arena = nullptr;
    Memory_Arena::Frame arena_frame;

    int window_size = 0;
    int hop_size = 0;
    int fft_size = 0;
    int harmonic_kernel_size = 0;
    int percussive_kernel_size = 0;
    int mask_power = 0;
    bool use_squares = false;

    void* fft_setup = nullptr;
    float* fft_io_data = nullptr;

    std::span<float> hann_window;
    std::span<float> window_in;
    std::span<float> leftover_windows_harm;
    std::span<float> leftover_windows_perc;
    int leftover_idx_harm {};
    int leftover_idx_perc {};

    // One running median per bin, stored as [fft_size / 2 + 1][harmonic_kernel_size].
    // Every median advances once per frame, so they all share a write position.
    std::span<float> median_windows {};
    std::span<int32_t> median_idxs {};
    int median_ptr {};
};

using complex = std::complex<float>;

/**
 * Creates an HPSS Processor for a given set of parameters.
 * All required memory for the HPSS processing is allocated here.
 */
HPSS_Processor init (Params params);

/** De-initializes an HPSS Processor and frees all allocate memory. */
void deinit (HPSS_Processor&);

/**
 * Resets the harmonic medians. Call this after allocating
 * proc.median_windows and proc.median_idxs yourself, instead of using init().
 */
void reset_harmonic_medians (HPSS_Processor& proc);

/**
 * Generates a harmonic and percussive signal for a hop of audio data.
 * The returned data is guaranteed to be valid until the next call to this
 * method.
 *
 * @param hop_data A span[proc.hop_size] of audio data.
 * @return A pair of span[proc.hop_size], with the order { harmonic, percussive }.
 */
std::pair<std::span<float>, std::span<float>> process_hop (HPSS_Processor& proc, std::span<const float> hop_data);

/**
 * Pushes a new hop of audio data into the processor.
 * Calling this method will reset the memory arena, thereby
 * invalidating the results of all the following methods.
 *
 * @param hop_data A span[proc.hop_size] of audio data.
 */
void push_new_hop (HPSS_Processor& proc, std::span<const float> hop_data);

/**
 * Computes an FFT frame from the given window.
 *
 * @param window_data A span[proc.window_size] of audio data.
 * @return A span[proc.fft_size / 2 + 1] of interleaved-complex FFT data.
 */
std::span<complex> process_forward_fft (HPSS_Processor& proc, std::span<const float> window_data);

/**
 * Computes the magnitudes of the FFT frame.
 * This will either be the absolute value or the squared value,
 * depending on the value of proc.mask_power.
 *
 * @param fft_frame A span[proc.fft_size / 2 + 1] of interleaved-complex FFT data.
 * @return A span[proc.fft_size / 2 + 1] of magnitude data.
 */
std::span<float> compute_fft_magnitudes (HPSS_Processor& proc, std::span<const complex> fft_frame);

/**
 * Computes the inverse FFT of the given FFT frame.
 *
 * @param fft_data A span[proc.fft_size / 2 + 1] of interleaved-complex FFT data.
 * @return A span[proc.window_size] of audio data.
 */
std::span<float> process_inverse_fft (HPSS_Processor& proc, std::span<const complex> fft_data);

/**
 * Generates a percussive (vertical) mask for some FFT magnitude data.
 * Note that unlike generate_harmonic_mask(), this method is "stateless".
 *
 * @param fft_abs_data A span[proc.fft_size / 2 + 1] of magnitude data.
 * @return A span[proc.fft_size / 2 + 1] of mask data.
 */
std::span<float> generate_percussive_mask (HPSS_Processor& proc, std::span<const float> fft_abs_data);

/**
 * Generates a harmonic (horizontal) mask for some FFT magnitude data.
 * Note that unlike generate_percussive_mask(), this method is "stateful".
 *
 * @param fft_abs_data A span[proc.fft_size / 2 + 1] of magnitude data.
 * @return A span[proc.fft_size / 2 + 1] of mask data.
 */
std::span<float> generate_harmonic_mask (HPSS_Processor& proc, std::span<const float> fft_abs_data);

/**
 * Balances the percussive and harmonic masks.
 *
 * @param percussive_mask A span[proc.fft_size / 2 + 1] of mask data.
 * @param harmonic_mask A span[proc.fft_size / 2 + 1] of mask data.
 */
void balance_masks (HPSS_Processor& proc, std::span<float> percussive_mask, std::span<float> harmonic_mask);

/**
 * Applies a spectral mask to an FFT frame.
 *
 * @param spectrum A span[proc.fft_size] of interleaved-complex FFT data.
 * @param mask A span[proc.fft_size / 2 + 1] of mask data.
 * @return A span[proc.fft_size] of interleaved-complex FFT data.
 */
std::span<complex> apply_spectral_mask (HPSS_Processor& proc, std::span<const complex> spectrum, std::span<const float> mask);

/**
 * Computes overlap-add processing for consecutive windows.
 *
 * @param window A span[proc.window_size] of audio data.
 * @param leftover_windows Storage for the overlapping tails of previous windows (e.g. proc.leftover_windows_harm).
 * @param leftover_idx The read/write index into leftover_windows (e.g. proc.leftover_idx_harm).
 * @return A span[proc.hop_size] of audio data.
 */
std::span<float> overlap_add (HPSS_Processor& proc,
                              std::span<const float> window,
                              std::span<float> leftover_windows,
                              int& leftover_idx);
}
