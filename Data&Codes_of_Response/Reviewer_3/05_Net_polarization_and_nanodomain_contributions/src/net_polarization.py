"""Vector averages and exact domain decomposition; no directional normalization before averaging."""
import numpy as np


def make_labels(groups, n):
    labels = np.zeros(n, dtype=np.int32)
    for j, group in enumerate(groups, 1):
        original = np.asarray(group).reshape(-1)
        assert np.all(original == np.rint(original))
        ids = original.astype(int) - 1
        assert len(ids) and len(np.unique(ids)) == len(ids)
        assert np.all((ids >= 0) & (ids < n)) and not np.any(labels[ids])
        labels[ids] = j
    return labels


def calculate(field_out, labels, scale):
    assert field_out.ndim == 2 and field_out.shape[1] == 3 and np.isfinite(field_out).all()
    p = field_out * scale
    n = len(p)
    magnitudes = np.linalg.norm(p, axis=1)
    net = p.mean(axis=0)
    net_mag = np.linalg.norm(net)
    axis = net / net_mag
    longitudinal = p @ axis
    summary = dict(N=n, P_net_xyz=net.tolist(), P_net_magnitude=float(net_mag),
                   mean_local_magnitude=float(magnitudes.mean()),
                   retention=float(net_mag/magnitudes.mean()),
                   cancellation_fraction=float(1-net_mag/magnitudes.mean()),
                   net_direction_unit=axis.tolist(), opposite_direction_fraction=float(np.mean(longitudinal < 0)),
                   positive_longitudinal_contribution=float(np.maximum(longitudinal, 0).mean()),
                   negative_longitudinal_contribution=float(np.minimum(longitudinal, 0).mean()))
    regions = []
    for name, mask in [('nanodomain', labels > 0), ('diffuse_interface', labels == 0)]:
        v = p[mask]
        mean = v.mean(0)
        contribution = v.sum(0)/n
        signed = contribution @ axis
        regions.append(dict(region=name, N=int(mask.sum()), fraction=float(mask.mean()),
                            mean_Px=float(mean[0]), mean_Py=float(mean[1]), mean_Pz=float(mean[2]),
                            mean_vector_magnitude=float(np.linalg.norm(mean)),
                            mean_local_magnitude=float(magnitudes[mask].mean()),
                            contribution_Px=float(contribution[0]), contribution_Py=float(contribution[1]), contribution_Pz=float(contribution[2]),
                            signed_net_contribution=float(signed), fraction_of_net=float(signed/net_mag),
                            directional_retention=float(np.linalg.norm(mean)/magnitudes[mask].mean())))
    domains = []
    sums = []
    for j in range(1, int(labels.max())+1):
        mask = labels == j
        v = p[mask]
        mean = v.mean(0)
        total = v.sum(0)
        sums.append(total)
        strength = np.linalg.norm(mean)
        angle = np.degrees(np.arccos(np.clip(mean @ axis / strength, -1, 1))) if strength else None
        domains.append(dict(domain_id=j, N=len(v), whole_volume_fraction=len(v)/n,
                            mean_Px=float(mean[0]), mean_Py=float(mean[1]), mean_Pz=float(mean[2]),
                            mean_vector_magnitude=float(strength), mean_local_magnitude=float(magnitudes[mask].mean()),
                            within_domain_retention=float(strength/magnitudes[mask].mean()),
                            signed_net_contribution=float(total @ axis/n), angle_to_net_deg=float(angle)))
    sums = np.array(sums)
    n_d = int(np.count_nonzero(labels))
    c = magnitudes[labels > 0].sum()
    b = np.linalg.norm(sums, axis=1).sum()
    a = np.linalg.norm(sums.sum(0))
    hierarchy = dict(N=n_d, n_domains=len(domains), local_scalar_mean=float(c/n_d),
                     sum_domain_resultant_magnitudes_per_cell=float(b/n_d), combined_domain_net_magnitude=float(a/n_d),
                     within_retention=float(b/c), between_retention=float(a/b), total_retention=float(a/c),
                     negative_contribution_domains=sum(d['signed_net_contribution'] < 0 for d in domains))
    assert 0 <= a <= b+1e-8 <= c+2e-8
    np.testing.assert_allclose(sum(np.array([r['contribution_Px'], r['contribution_Py'], r['contribution_Pz']]) for r in regions), net, atol=1e-12)
    np.testing.assert_allclose(sum(r['signed_net_contribution'] for r in regions), net_mag, atol=1e-12)
    np.testing.assert_allclose(hierarchy['within_retention']*hierarchy['between_retention'], hierarchy['total_retention'], atol=1e-14)
    return p, summary, regions, domains, hierarchy


def erosion_sensitivity(p, labels, coords):
    occupied = set(map(tuple, coords))
    rows = []
    for layer in range(3):
        if layer:
            occupied = {q for q in occupied if all(
                tuple(q[k]+offset if k == axis else q[k] for k in range(3)) in occupied
                for axis in range(3) for offset in (-1, 1))}
        retained = np.array([tuple(q) in occupied for q in coords])
        for name, selected in [('all', retained), ('nanodomain', retained & (labels > 0)),
                                ('diffuse_interface', retained & (labels == 0))]:
            values = p[selected]
            mean = values.mean(0)
            local = np.linalg.norm(values, axis=1).mean()
            rows.append(dict(eroded_layers=layer, region=name, N=len(values),
                             P_net_x=float(mean[0]), P_net_y=float(mean[1]), P_net_z=float(mean[2]),
                             P_net_magnitude=float(np.linalg.norm(mean)), mean_local_magnitude=float(local),
                             retention=float(np.linalg.norm(mean)/local)))
    return rows
