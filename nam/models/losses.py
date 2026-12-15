# File: losses.py
# Created Date: Sunday January 22nd 2023
# Author: Steven Atkinson (steven@atkinson.mn)

"""
Loss functions
"""

from typing import Optional as _Optional

import torch as _torch

from .._dependencies.auraloss.freq import (
    MultiResolutionSTFTLoss as _MultiResolutionSTFTLoss,
)


def apply_pre_emphasis_filter(x: _torch.Tensor, coef: float) -> _torch.Tensor:
    """
    Apply first-order pre-emphsis filter

    :param x: (*, L)
    :param coef: The coefficient

    :return: (*, L-1)
    """
    return x[..., 1:] - coef * x[..., :-1]


def esr(preds: _torch.Tensor, targets: _torch.Tensor) -> _torch.Tensor:
    """
    ESR of (a batch of) predictions & targets

    :param preds: (N,) or (B,N)
    :param targets: Same as preds
    :return: ()
    """
    if preds.ndim == 1 and targets.ndim == 1:
        preds, targets = preds[None], targets[None]
    if preds.ndim != 2:
        raise ValueError(
            f"Expect 2D predictions (batch_size, num_samples). Got {preds.shape}"
        )
    if targets.ndim != 2:
        raise ValueError(
            f"Expect 2D targets (batch_size, num_samples). Got {targets.shape}"
        )
    return _torch.mean(
        _torch.mean(_torch.square(preds - targets), dim=1)
        / _torch.mean(_torch.square(targets), dim=1)
    )


def multi_resolution_stft_loss(
    preds: _torch.Tensor,
    targets: _torch.Tensor,
    loss_func: _Optional[_MultiResolutionSTFTLoss] = None,
    device: _Optional[_torch.device] = None,
) -> _torch.Tensor:
    """
    Experimental Multi Resolution Short Time Fourier Transform Loss using auraloss implementation.
    B: Batch size
    L: Sequence length

    :param preds: (B,L)
    :param targets: (B,L)
    :param loss_func: A pre-initialized instance of the loss function module. Providing
        this saves time.
    :param device: If provided, send the preds and targets to the provided device.
    :return: ()
    """

    def ensure_shape(z: _torch.Tensor) -> _torch.Tensor:
        """
        Required for auraloss v0.4

        :param z: (L,) or (B,L)
        :return: (B,C,L)
        """
        if z.ndim == 1:
            return z[None, None, :]
        elif z.ndim == 2:
            return z[:, None, :]
        else:
            assert z.ndim == 3, f"Expected 1D or 2D tensor. Got {z.shape}"
            return z

    loss_func = _MultiResolutionSTFTLoss() if loss_func is None else loss_func
    if device is not None:
        preds, targets = [z.to(device) for z in (preds, targets)]
    preds, targets = [ensure_shape(z) for z in (preds, targets)]
    return loss_func(preds, targets)


def mse(preds: _torch.Tensor, targets: _torch.Tensor) -> _torch.Tensor:
    """
    MSE loss
    """
    return _torch.nn.functional.mse_loss(preds, targets)


def mse_fft(preds: _torch.Tensor, targets: _torch.Tensor) -> _torch.Tensor:
    """
    Fourier loss

    :param preds: (N,) or (B,N)
    :param targets: Same as preds
    :return: ()
    """
    fp = _torch.fft.fft(preds)
    ft = _torch.fft.fft(targets)
    e = fp - ft
    return _torch.mean(_torch.square(e.abs()))


def low_frequency_bandpass(
    x: _torch.Tensor,
    sample_rate: float = 48_000.0,
    low_hz: float = 60.0,
    high_hz: float = 250.0,
) -> _torch.Tensor:
    """
    Apply a differentiable zero-phase 60-250 Hz bandpass to the final axis.

    The FFT band mask avoids filtering state and makes the operation portable
    across training devices.
    """
    if x.ndim not in (1, 2):
        raise ValueError(
            f"Expected a 1D or 2D waveform tensor. Got shape {tuple(x.shape)}"
        )
    if x.shape[-1] == 0:
        raise ValueError("Cannot filter an empty waveform")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not 0.0 <= low_hz < high_hz <= sample_rate / 2.0:
        raise ValueError("Invalid bandpass frequency range")

    original_shape = x.shape
    batched = x.ndim == 2
    if not batched:
        x = x.unsqueeze(0)

    spectrum = _torch.fft.rfft(x, dim=-1)
    frequencies = _torch.fft.rfftfreq(x.shape[-1], d=1.0 / sample_rate).to(x.device)
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    filtered = _torch.fft.irfft(spectrum * mask, n=x.shape[-1], dim=-1)
    if not batched:
        filtered = filtered.squeeze(0)
    assert filtered.shape == original_shape
    return filtered


def rms_envelope(
    x: _torch.Tensor,
    window_size: int,
    epsilon: float = 1e-8,
) -> _torch.Tensor:
    """Return a same-length sliding RMS envelope over the final axis."""
    if x.ndim not in (1, 2):
        raise ValueError(
            f"Expected a 1D or 2D waveform tensor. Got shape {tuple(x.shape)}"
        )
    if window_size < 1:
        raise ValueError("window_size must be positive")

    length = x.shape[-1]
    if length == 0:
        raise ValueError("Cannot compute an RMS envelope for an empty waveform")

    was_1d = x.ndim == 1
    if was_1d:
        x = x.unsqueeze(0)
    squared = x * x

    if length < window_size:
        envelope = _torch.sqrt(squared.mean(dim=-1, keepdim=True) + epsilon)
        envelope = envelope.expand_as(squared)
    else:
        pad = window_size // 2
        left_pad = pad
        right_pad = window_size - 1 - left_pad
        padded = _torch.nn.functional.pad(squared, (left_pad, right_pad), mode="replicate")
        mean_square = _torch.nn.functional.avg_pool1d(
            padded.unsqueeze(1), kernel_size=window_size, stride=1
        ).squeeze(1)
        envelope = _torch.sqrt(mean_square + epsilon)

    if was_1d:
        envelope = envelope.squeeze(0)
    return envelope


def low_end_dynamic_loss(
    preds: _torch.Tensor,
    targets: _torch.Tensor,
    sample_rate: float = 48_000.0,
    low_hz: float = 60.0,
    high_hz: float = 250.0,
    envelope_window_sizes: _Optional[tuple[int, ...]] = None,
) -> tuple[_torch.Tensor, _torch.Tensor]:
    """
    Compute low-frequency band ESR and multi-window RMS envelope loss.

    Returns ``(band_loss, envelope_loss)``.
    """
    if preds.shape != targets.shape:
        raise ValueError(
            f"preds and targets must have matching shapes. "
            f"Got {tuple(preds.shape)} and {tuple(targets.shape)}"
        )
    if preds.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D predictions and targets. Got {preds.shape}"
        )

    window_sizes = (
        (960, 2400, 4800)
        if envelope_window_sizes is None
        else tuple(envelope_window_sizes)
    )
    pred_band = low_frequency_bandpass(
        preds, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz
    )
    target_band = low_frequency_bandpass(
        targets, sample_rate=sample_rate, low_hz=low_hz, high_hz=high_hz
    )
    if pred_band.ndim == 1:
        pred_band = pred_band.unsqueeze(0)
        target_band = target_band.unsqueeze(0)
    denominator = _torch.mean(_torch.square(target_band), dim=-1).clamp_min(1e-12)
    band_loss = _torch.mean(
        _torch.mean(_torch.square(pred_band - target_band), dim=-1) / denominator
    )

    envelope_losses = [
        _torch.mean(
            _torch.abs(
                rms_envelope(pred_band, window_size)
                - rms_envelope(target_band, window_size)
            )
        )
        for window_size in window_sizes
    ]
    envelope_loss = _torch.stack(envelope_losses).mean()
    return band_loss, envelope_loss
