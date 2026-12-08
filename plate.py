"""Legendre–Galerkin model of a piezoelectric plate in vacuum."""

from functools import lru_cache
import json
from pathlib import Path


import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legvander
from scipy.io import loadmat
from scipy.linalg import eigh, null_space, solve

K = np.arange(20, 161, 2) / 10
H = .505
BOUNDARIES = ('OO','OS','SS')
EPS_VACUUM = 8.8541878188e-12
ELASTIC_SCALE = 1e11
DIELECTRIC_SCALE = 40 * EPS_VACUUM
ROOT = Path(__file__).resolve().parent
MATERIALS = {}
VOIGT = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])
VOIGT_PAIRS = np.array([[0, 0], [1, 1], [2, 2], [1, 2], [0, 2], [0, 1]])


def cut_rotation(angle):
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[1., 0., 0.], [0., cos, sin], [0., -sin, cos]])


def configure(coefficients):
    """Replace the crystal-frame shear coefficient and rotate back to the cut."""
    source = ROOT / 'data/material.json'
    published = json.loads(source.read_text(encoding='utf-8'))
    cut = np.array(published['E'])[:, VOIGT]
    uncut = rotate(cut, cut_rotation(-38))
    j, k = VOIGT_PAIRS.T
    MATERIALS.update(published=published, uncoupled=published | {'E': np.zeros((3, 6)).tolist()})
    for hypothesis, coefficient in coefficients.items():
        tensor = uncut.copy()
        tensor[0, 0, 2] = tensor[0, 2, 0] = tensor[1, 1, 2] = tensor[1, 2, 1] = coefficient
        recut = rotate(tensor, cut_rotation(38))
        MATERIALS[hypothesis] = published | {'E': recut[:, j, k].tolist()}
    galerk_matrices.cache_clear()
    real_curves.cache_clear()


def rotate(tensor, rotation):
    turned = tensor
    for index in range(tensor.ndim):
        turned = np.moveaxis(np.tensordot(rotation, turned, axes=(1, index)), 0, index)
    return turned


@lru_cache(None)
def galerk_matrices(direction, boundary, model, degree=18):
    material = MATERIALS[model]
    v_idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (0, 2): 4, (0, 1): 5}
    stiffness = np.empty((3, 3, 3, 3))
    piezo = np.empty((3, 3, 3))
    for i, j, a, b in np.ndindex(stiffness.shape):
        row, column = v_idx[tuple(sorted((i, j)))], v_idx[tuple(sorted((a, b)))]
        stiffness[i, j, a, b] = material['C'][row][column]
    for i, j, a in np.ndindex(piezo.shape):
        piezo[i, j, a] = material['E'][i][v_idx[tuple(sorted((j, a)))]]
    theta = np.deg2rad(direction)
    rotation = np.eye(3)
    rotation[:2, :2] = [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    stiffness = rotate(stiffness, rotation) / ELASTIC_SCALE
    piezo = rotate(piezo, rotation) / np.sqrt(ELASTIC_SCALE * DIELECTRIC_SCALE)
    dielectric = rotate(np.array(material['epsr']), rotation) * EPS_VACUUM / DIELECTRIC_SCALE

    def constitutive(derivative, flux):
        block = np.zeros((4, 4))
        block[:3, :3] = stiffness[derivative, :, :, flux]
        block[:3, 3] = piezo[flux, derivative]
        block[3, :3] = piezo[derivative, flux]
        block[3, 3] = -dielectric[derivative, flux]
        return block

    # Use polynomial test and trial functions and exact Gaussian quadrature on [-1/2, 1/2].
    nodes, weights = leggauss(degree + 2)
    w = weights / 2
    basis = legvander(nodes, degree)
    derivatives = 2 * legvander(nodes, degree - 1) @ legder(np.eye(degree + 1), axis=0)
    gram = basis.T @ (w[:, None] * basis)
    deriv_gram = derivatives.T @ (w[:, None] * derivatives)
    mixed = derivatives.T @ (w[:, None] * basis)
    face = legvander(np.array([-1., 1.]), degree)
    x, z = 0, 2
    b = constitutive(z, x)
    a2 = np.kron(constitutive(x, x), gram)
    a1 = 1j * (np.kron(b, mixed) - np.kron(b.T, mixed.T))
    a0 = np.kron(constitutive(z, z), deriv_gram)
    mass = np.kron(np.diag([1., 1., 1., 0.]), gram)
    for face_id, condition in enumerate(reversed(boundary)):
        if condition == 'O':
            outer = np.outer(face[face_id], face[face_id])
            a1[3*(degree+1):, 3*(degree+1):] -= EPS_VACUUM / DIELECTRIC_SCALE * outer
    short = [face[face_id] for face_id, condition in enumerate(reversed(boundary)) if condition == 'S']
    phi = np.eye(degree+1) if not short else null_space(np.array(short))
    n_displacement = 3 * (degree + 1)
    projection = np.zeros((4 * (degree + 1), n_displacement + phi.shape[1]))
    projection[:n_displacement, :n_displacement] = np.eye(n_displacement)
    projection[n_displacement:, n_displacement:] = phi
    scaled = tuple(projection.T @ operator @ projection for operator in (a0, a1, a2, mass))
    return scaled, np.sqrt(ELASTIC_SCALE / material['rho']), n_displacement


@lru_cache(None)
def real_curves(direction, boundary, model, degree=18):
    """Return the ten lowest frequencies and their surface-normal amplitudes."""
    (a0, a1, a2, mass), speed, n = galerk_matrices(direction, boundary, model, degree)
    physical_basis = legvander(-np.cos(np.linspace(0, np.pi, 20)), degree)
    mh = mass[:n, :n]
    frequencies, polarizations = [], []
    for kh in K * H:
        pencil = a0 + kh * a1 + kh**2 * a2
        cross = pencil[:n, n:]
        condensed = pencil[:n, :n] - cross @ solve(pencil[n:, n:], cross.conj().T, assume_a='her')
        low, vectors = eigh(condensed, mh, subset_by_index=[0, 9])
        frequency = np.sqrt(low) * speed / (2 * np.pi * H * 1000)
        displacement = np.einsum('zn,cnm->czm', physical_basis, vectors.reshape(3, degree+1, -1))
        polarization = (abs(displacement[2, 0]) + abs(displacement[2, -1])) / np.linalg.norm(
            displacement.reshape(60, -1), axis=0
        )
        frequencies.append(frequency)
        polarizations.append(polarization)
    return np.asarray(frequencies), np.asarray(polarizations)


def fft_map(record, gated):
    """Reduce a space-time laser scan to a positive-wavenumber spectrum."""
    keep = ['pos', 't_vec_scope', 'traces']
    source = loadmat(record, variable_names=keep, squeeze_me=True)
    order = np.argsort(source['pos'])
    positions, times = source['pos'][order], source['t_vec_scope']
    signal = source['traces'][order, :].copy()
    signal -= signal[:, :np.searchsorted(times, 0)].mean(axis=1)[:, None]
    if gated:
        indicator = np.zeros_like(signal)
        early = np.searchsorted(times, positions / 7000, side='left')
        late = np.searchsorted(times, positions / 500, side='right')
        for index in np.flatnonzero(positions > 0):
            indicator[index, early[index]:late[index]] = 1.
        for axis, size in [(0, 11), (1, 101)]:
            window = np.hanning(size)
            indicator = np.apply_along_axis(np.convolve, axis, indicator, window / window.sum(), 'same')
        signal *= indicator
    signal *= np.hanning(len(positions))[:, None]
    nx = 1024
    nt = 8192 if len(times)<=8192 else 16384
    dx = np.median(np.diff(positions))
    dt = np.median(np.diff(times))
    df = 1e-6 / (nt * dt)
    bins = np.arange(round(2 / df), round(14 / df))
    image = np.fft.rfft2(signal, s=(nx, nt), axes=(0, 1))[:, bins]
    positive = np.arange(nx//2)
    response = (np.abs(image[positive]) + np.abs(image[(-positive) % nx])) * bins
    delta = 2 * np.pi / (nx * dx * 1000)
    return response, delta, df, bins[0]


def score(image, frequencies, selection, bin_widths, denominator):
    dk, df, f0 = bin_widths
    kcoords = np.broadcast_to(K[:, None] / dk, frequencies.shape)[selection]
    fcoords = frequencies[selection] / df - f0
    valid = ((0 <= kcoords) & (kcoords <= image.shape[0]-1) &
             (0 <= fcoords) & (fcoords <= image.shape[1]-1))
    k0 = np.minimum(kcoords[valid].astype(int), image.shape[0]-2)
    f1 = np.minimum(fcoords[valid].astype(int), image.shape[1]-2)
    u = kcoords[valid] - k0
    v = fcoords[valid] - f1
    amplitude = np.zeros(np.count_nonzero(selection))
    amplitude[valid] = ((1-u) * ((1-v)*image[k0, f1] + v*image[k0, f1+1]) +
                             u * ((1-v)*image[k0+1, f1] + v*image[k0+1, f1+1]))
    return float(np.log(1 + amplitude / denominator).mean())
