import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from wavez.plotting import gif_animation, hue

x = np.linspace(-5, 5, 20)
X, Y = np.meshgrid(x, x)
field = (X + 1j * Y) * np.exp(-(X**2 + Y**2) / 8)
z_values = np.linspace(0, 10, 4)
frames = np.array([field * np.exp(1j * z) for z in z_values])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_to_rgb():
    rgb = hue.to_rgb(field)
    assert rgb.shape == (20, 20, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1
    assert np.all(hue.to_rgb(np.zeros((3, 3))) == 0)
    np.testing.assert_allclose(hue.to_rgb(np.array([[-1.0, 0.5]]))[0, 1], [0, 0.5, 0.5], atol=0.02)


def test_static_plots():
    hue.plot(field, R=4, x=x)
    _, axes = hue.plot_hue_amplitude(field, R=4, x=x, normalize=False)
    assert len(axes) == 2
    for scale in ("global", "panel"):
        hue.plot_polarization(field, 0.1 * field, R=4, x=x, scale=scale)
    with pytest.raises(ValueError, match="scale"):
        hue.plot_polarization(field, field, scale="frame")


@pytest.mark.parametrize("scale", ["global", "panel", "frame"])
def test_gifs_are_saved_to_the_given_path(tmp_path, scale):
    intensity_path = tmp_path / "new_folder" / "intensity.gif"
    gif_animation.intensity_gif(np.abs(frames)**2, z_values, R=4, x=x, scale=scale,
                                filename=intensity_path)
    hue_path = tmp_path / "hue.gif"
    gif_animation.hue_gif((frames, frames), z_values, x=x, field_num=2, scale=scale,
                          filename=hue_path)
    for path in (intensity_path, hue_path):
        with Image.open(path) as gif:
            assert gif.n_frames == len(z_values)


def test_gif_wrong_input():
    with pytest.raises(ValueError, match="field_num"):
        gif_animation.hue_gif(frames, z_values, field_num=2, save=False)
    with pytest.raises(ValueError, match="frames"):
        gif_animation.hue_gif(frames, z_values[:2], save=False)
