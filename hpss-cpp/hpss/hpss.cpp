#include "hpss.hpp"

#include <algorithm>
#include <complex>
#include <limits>
#include <numeric>

#include "util/median.hpp"
#include "util/power.hpp"
#include <chowdsp_fft.h>

namespace hpss
{
static Median get_harmonic_median (HPSS_Processor& proc, int bin)
{
    return {
        .window = proc.median_windows.data() + bin * proc.harmonic_kernel_size,
        .idxs = proc.median_idxs.data() + bin * proc.harmonic_kernel_size,
        .ptr = proc.median_ptr,
        .window_size = proc.harmonic_kernel_size,
    };
}

HPSS_Processor init (Params params)
{
    HPSS_Processor proc {};

    proc.window_size = params.window_size;
    proc.hop_size = params.window_size / params.hop_factor;
    proc.fft_size = params.window_size * params.zero_pad;
    proc.harmonic_kernel_size = params.harmonic_kernel_size;
    proc.percussive_kernel_size = params.percussive_kernel_size;
    proc.mask_power = params.mask_power;
    proc.use_squares = proc.mask_power > 2 && proc.mask_power % 2 == 0;

    const auto leftover_windows_size = (params.hop_factor - 1) * (proc.window_size - proc.hop_size);
    const auto medians_count = proc.fft_size / 2 + 1;
    proc.arena = new Memory_Arena {
        1 * proc.fft_size * sizeof (complex)
        + 3 * proc.window_size * sizeof (float)
        + 2 * leftover_windows_size * sizeof (float)
        + 2 * proc.hop_size * sizeof (float)
        + 5 * (proc.fft_size / 2 + 8) * sizeof (float)
        + medians_count * proc.harmonic_kernel_size * (sizeof (float) + sizeof (int32_t))
        + 2048
    };

    proc.fft_setup = chowdsp::fft::fft_new_setup (proc.fft_size, chowdsp::fft::FFT_REAL);
    proc.fft_io_data = static_cast<float*> (chowdsp::fft::aligned_malloc (2 * proc.fft_size * sizeof (complex)));

    const auto window_gain = params.hop_factor == 1 ? 1.0f : (2.0f / (float) params.hop_factor);
    proc.hann_window = proc.arena->make_span<float> (proc.window_size, 32);
    for (int n = 0; n < proc.window_size; ++n)
    {
        const auto sine = std::sin ((float) n * (float) M_PI / (float) proc.window_size);
        proc.hann_window[n] = window_gain * sine * sine;
    }

    proc.window_in = proc.arena->make_span<float> (proc.window_size, 32);
    std::fill (proc.window_in.begin(), proc.window_in.end(), 0.0f);
    proc.leftover_windows_harm = proc.arena->make_span<float> (leftover_windows_size, 32);
    std::fill (proc.leftover_windows_harm.begin(), proc.leftover_windows_harm.end(), 0.0f);
    proc.leftover_windows_perc = proc.arena->make_span<float> (leftover_windows_size, 32);
    std::fill (proc.leftover_windows_perc.begin(), proc.leftover_windows_perc.end(), 0.0f);

    proc.median_windows = proc.arena->make_span<float> (medians_count * proc.harmonic_kernel_size);
    proc.median_idxs = proc.arena->make_span<int32_t> (medians_count * proc.harmonic_kernel_size);
    reset_harmonic_medians (proc);

    proc.arena_frame = proc.arena->create_frame();

    return proc;
}

void deinit (HPSS_Processor& proc)
{
    chowdsp::fft::aligned_free (proc.fft_io_data);
    chowdsp::fft::fft_destroy_setup (proc.fft_setup);

    proc.arena_frame = {};
    delete proc.arena;
}

void reset_harmonic_medians (HPSS_Processor& proc)
{
    for (int n = 0; n < proc.fft_size / 2 + 1; ++n)
        get_harmonic_median (proc, n).init();
    proc.median_ptr = proc.harmonic_kernel_size / 2;
}

std::span<complex> process_forward_fft (HPSS_Processor& proc, std::span<const float> window_data)
{
    // zero-pad
    std::copy (window_data.begin(), window_data.end(), proc.fft_io_data);
    std::fill (proc.fft_io_data + proc.window_size, proc.fft_io_data + proc.fft_size, 0.0f);

    chowdsp::fft::fft_transform (proc.fft_setup,
                                 proc.fft_io_data,
                                 proc.fft_io_data,
                                 nullptr, // optional "work buffer"
                                 chowdsp::fft::FFT_FORWARD);

    const auto fft_out = proc.arena->make_span<complex> (proc.fft_size / 2 + 1, 32);
    std::copy (reinterpret_cast<complex*> (proc.fft_io_data),
               reinterpret_cast<complex*> (proc.fft_io_data) + proc.fft_size / 2,
               fft_out.data());
    fft_out.back() = fft_out.front().imag();
    fft_out.front() = fft_out.front().real();

    return fft_out;
}

std::span<float> compute_fft_magnitudes (HPSS_Processor& proc, std::span<const complex> fft_frame)
{
    const auto fft_abs_data = proc.arena->make_span<float> (proc.fft_size / 2 + 1, 32);

    // If mask_power is a multiple of 2, we compute the squared FFT values instead of absolute FFT values,
    // which saves us a lot of std::sqrt calls. Then later we can use half the mask power when combining the
    // masks, which saves us a bunch of multiplies!
    if (proc.use_squares)
    {
        fft_abs_data[0] = power::ipow<2> (fft_frame[0].real());
        fft_abs_data[proc.fft_size / 2] = power::ipow<2> (fft_frame[proc.fft_size / 2].real());
        for (int n = 1; n < proc.fft_size / 2; ++n)
            fft_abs_data[n] = power::ipow<2> (fft_frame[n].real()) + power::ipow<2> (fft_frame[n].imag());
    }
    else
    {
        fft_abs_data[0] = fft_frame[0].real();
        fft_abs_data[proc.fft_size / 2] = fft_frame[proc.fft_size / 2].real();
        for (int n = 1; n < proc.fft_size / 2; ++n)
            fft_abs_data[n] = std::sqrt (power::ipow<2> (fft_frame[n].real()) + power::ipow<2> (fft_frame[n].imag()));
    }

    return fft_abs_data;
}

std::span<float> process_inverse_fft (HPSS_Processor& proc, std::span<const complex> fft_data)
{
    // The real FFT stores the (purely real) Nyquist bin in the imaginary slot of the DC bin.
    std::copy (fft_data.begin(), fft_data.end() - 1, reinterpret_cast<complex*> (proc.fft_io_data));
    proc.fft_io_data[1] = fft_data.back().real();

    chowdsp::fft::fft_transform (proc.fft_setup,
                                 proc.fft_io_data,
                                 proc.fft_io_data,
                                 nullptr, // optional "work buffer"
                                 chowdsp::fft::FFT_BACKWARD);

    const auto norm_gain = 1.0f / static_cast<float> (proc.fft_size);
    const auto ifft_out = proc.arena->make_span<float> (proc.window_size, 32);
    for (int n = 0; n < proc.window_size; ++n)
        ifft_out[n] = proc.fft_io_data[n] * norm_gain;

    return ifft_out;
}

std::span<float> generate_percussive_mask (HPSS_Processor& proc, std::span<const float> fft_abs_data)
{
    const auto num_bins = proc.fft_size / 2 + 1;
    const auto kernel_size = proc.percussive_kernel_size;
    const auto half_kernel = kernel_size / 2;
    assert (num_bins >= kernel_size);

    const auto percussive_mask = proc.arena->make_span<float> (num_bins, 32);
    const auto frame = proc.arena->create_frame();

    // Near the edges, take the median of whichever bins are in range.
    const auto edge_scratch = proc.arena->make_span<float> (kernel_size);
    const auto truncated_median = [&] (int n)
    {
        const auto start = std::max (n - half_kernel, 0);
        const auto end = std::min (n + half_kernel + 1, num_bins);
        const auto temp = edge_scratch.first ((size_t) (end - start));
        std::copy (fft_abs_data.begin() + start, fft_abs_data.begin() + end, temp.begin());
        std::nth_element (temp.begin(), temp.begin() + (std::ptrdiff_t) temp.size() / 2, temp.end());
        return temp[temp.size() / 2];
    };

    for (int n = 0; n < half_kernel; ++n)
    {
        percussive_mask[n] = truncated_median (n);
        percussive_mask[num_bins - 1 - n] = truncated_median (num_bins - 1 - n);
    }

    // After kernel_size pushes, the median's window holds only real bins.
    auto* median = Median::create (*proc.arena, kernel_size);
    for (int n = 0; n < kernel_size - 1; ++n)
        median->push_and_return (fft_abs_data[n]);

    for (int n = half_kernel; n < num_bins - half_kernel; ++n)
        percussive_mask[n] = median->push_and_return (fft_abs_data[n + half_kernel]);

    return percussive_mask;
}

std::span<float> generate_harmonic_mask (HPSS_Processor& proc, std::span<const float> fft_abs_data)
{
    const auto harmonic_mask = proc.arena->make_span<float> (proc.fft_size / 2 + 1, 32);
    for (int n = 0; n < proc.fft_size / 2 + 1; ++n)
        harmonic_mask[n] = get_harmonic_median (proc, n).push_and_return (fft_abs_data[n]);

    proc.median_ptr = (proc.median_ptr == proc.harmonic_kernel_size - 1) ? 0 : proc.median_ptr + 1;
    return harmonic_mask;
}

static void apply_power (int exp, std::span<float> data)
{
#define HPSS_POWER_EXP(exp_val)             \
    case (exp_val):                         \
        for (auto& x : data)                \
            x = power::ipow<(exp_val)> (x); \
        return

    switch (exp)
    {
        case 0:
            std::fill (data.begin(), data.end(), 1.0f);
            return;
        case 1:
            return;
            HPSS_POWER_EXP (2);
            HPSS_POWER_EXP (3);
            HPSS_POWER_EXP (4);
            HPSS_POWER_EXP (5);
            HPSS_POWER_EXP (6);
            HPSS_POWER_EXP (7);
            HPSS_POWER_EXP (8);
            HPSS_POWER_EXP (9);
            HPSS_POWER_EXP (10);
            HPSS_POWER_EXP (11);
            HPSS_POWER_EXP (12);
            HPSS_POWER_EXP (13);
            HPSS_POWER_EXP (14);
            HPSS_POWER_EXP (15);
            HPSS_POWER_EXP (16);
        default:
            return;
    }
}

void balance_masks (HPSS_Processor& proc, std::span<float> percussive_mask, std::span<float> harmonic_mask)
{
    // See comment in compute_fft_magnitudes().
    const auto effective_mask_power = proc.use_squares ? proc.mask_power / 2 : proc.mask_power;
    apply_power (effective_mask_power, percussive_mask);
    apply_power (effective_mask_power, harmonic_mask);

    for (int n = 0; n < (int) percussive_mask.size(); ++n)
    {
        static constexpr auto eps = std::numeric_limits<float>::epsilon();

        const auto H_p = harmonic_mask[n];
        const auto P_p = percussive_mask[n];
        const auto denom = 1.0f / (H_p + P_p + eps);

        harmonic_mask[n] = H_p * denom;
        percussive_mask[n] = P_p * denom;
    }
}

std::span<complex> apply_spectral_mask (HPSS_Processor& proc, std::span<const complex> spectrum, std::span<const float> mask)
{
    const auto spectrum_out = proc.arena->make_span<complex> (spectrum.size(), 32);

    const auto M = mask.size();
    for (int n = 0; n < M; ++n)
        spectrum_out[n] = spectrum[n] * mask[n];

    return spectrum_out;
}

std::span<float> overlap_add (HPSS_Processor& proc,
                              std::span<const float> window,
                              std::span<float> leftover_windows,
                              int& leftover_idx)
{
    const auto hop_out = proc.arena->make_span<float> (proc.hop_size, 32);
    if (proc.hop_size == proc.window_size)
    {
        std::copy (window.begin(), window.end(), hop_out.begin());
    }
    else if (proc.hop_size == proc.window_size / 2)
    {
        for (int n = 0; n < proc.hop_size; ++n)
        {
            hop_out[n] = window[n] * proc.hann_window[n];
            hop_out[n] += leftover_windows[n] * proc.hann_window[proc.hop_size + n];
        }
        std::copy (window.begin() + proc.hop_size, window.end(), leftover_windows.begin());
    }
    else
    {
        for (int n = 0; n < proc.hop_size; ++n)
            hop_out[n] = window[n] * proc.hann_window[n];

        const auto hop_factor = proc.window_size / proc.hop_size;
        const auto leftover_size = proc.window_size - proc.hop_size;
        for (int hop_idx = 0; hop_idx < hop_factor - 1; ++hop_idx)
        {
            const auto lop_idx = (hop_idx + leftover_idx) % (hop_factor - 1);
            const auto leftover_window = leftover_windows.subspan (lop_idx * leftover_size, leftover_size);

            const auto lop_offset = leftover_size - (hop_idx + 1) * proc.hop_size;
            const auto hann_offset = proc.window_size - (hop_idx + 1) * proc.hop_size;
            for (int n = 0; n < proc.hop_size; ++n)
                hop_out[n] += leftover_window[lop_offset + n] * proc.hann_window[hann_offset + n];

            if (hop_idx == 0)
                std::copy (window.begin() + proc.hop_size, window.end(), leftover_window.begin());
        }

        leftover_idx = (leftover_idx + 1) % (hop_factor - 1);
    }

    return hop_out;
}

void push_new_hop (HPSS_Processor& proc, std::span<const float> hop_data)
{
    proc.arena->reset_to_frame (proc.arena_frame);

    if (proc.hop_size == proc.window_size)
    {
        std::copy (hop_data.begin(), hop_data.end(), proc.window_in.begin());
    }
    else if (proc.hop_size == proc.window_size / 2)
    {
        std::copy (proc.window_in.begin() + proc.hop_size, proc.window_in.end(), proc.window_in.begin());
        std::copy (hop_data.begin(), hop_data.end(), proc.window_in.begin() + proc.hop_size);
    }
    else
    {
        // We could use the sample logic as in the case above,
        // but we need this extra logic to avoid memory aliasing.
        const auto hop_factor = proc.window_size / proc.hop_size;
        for (int hop_idx = 0; hop_idx < hop_factor - 1; ++hop_idx)
        {
            std::copy (proc.window_in.begin() + (hop_idx + 1) * proc.hop_size,
                       proc.window_in.begin() + (hop_idx + 2) * proc.hop_size,
                       proc.window_in.begin() + hop_idx * proc.hop_size);
        }

        std::copy (hop_data.begin(), hop_data.end(), proc.window_in.begin() + (proc.window_size - proc.hop_size));
    }
}

std::pair<std::span<float>, std::span<float>> process_hop (HPSS_Processor& proc, std::span<const float> hop_data)
{
    push_new_hop (proc, hop_data);

    const auto fft_frame = process_forward_fft (proc, proc.window_in);
    const auto fft_abs_data = compute_fft_magnitudes (proc, fft_frame);

    const auto percussive_mask = generate_percussive_mask (proc, fft_abs_data);
    const auto harmonic_mask = generate_harmonic_mask (proc, fft_abs_data);
    balance_masks (proc, percussive_mask, harmonic_mask);

    const auto harmonic_spectrum = apply_spectral_mask (proc, fft_frame, harmonic_mask);
    const auto harmonic_out = process_inverse_fft (proc, harmonic_spectrum);

    const auto percussive_spectrum = apply_spectral_mask (proc, fft_frame, percussive_mask);
    const auto percussive_out = process_inverse_fft (proc, percussive_spectrum);

    const auto hop_harmonic = overlap_add (proc, harmonic_out, proc.leftover_windows_harm, proc.leftover_idx_harm);
    const auto hop_percussive = overlap_add (proc, percussive_out, proc.leftover_windows_perc, proc.leftover_idx_perc);

    return { hop_harmonic, hop_percussive };
}
} // namespace hpss
