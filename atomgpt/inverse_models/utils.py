from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
import numpy as np
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from jarvis.core.atoms import Atoms
import numpy as np
from jarvis.core.atoms import Atoms
import re
from scipy.signal import find_peaks

# from jarvis.analysis.diffraction.xrd import smooth_xrd
from sklearn.metrics import mean_absolute_error
from jarvis.analysis.diffraction.xrd import XRD
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


def baseline_als(y, lam, p, niter=10):
    """ALS baseline correction to remove broad background trends."""
    L = len(y)
    D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
    w = np.ones(L)
    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = W + lam * D.dot(D.transpose())
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def sharpen_peaks(y, sigma=0.5):
    """Sharpen peaks using a narrow Gaussian filter."""
    # Use a very small sigma to reduce peak broadening
    y_sharp = gaussian_filter1d(y, sigma=sigma, mode="constant")
    return y_sharp


def recast_array(
    x_original=[], y_original=[], x_new=np.arange(0, 90, 1), tol=0.1
):
    x_original = np.array(x_original)
    # Initialize the new y array with NaNs or a default value
    y_new = np.zeros_like(x_new, dtype=np.float64)
    # y_new = np.full_like(x_new, 0, dtype=np.float64)

    # Fill the corresponding bins
    for x_val, y_val in zip(x_original, y_original):
        closest_index = np.abs(
            x_new - x_val
        ).argmin()  # Find the closest x_new index
        y_new[closest_index] = y_val
    # y_new[y_new<tol]=0
    return x_new, y_new


def smooth_xrd(atoms=None, thetas=[0, 90], intvl=0.3, sep=";"):
    # def smooth_xrd(atoms=None, thetas=[0, 90], intvl=0.5):
    a, b, c = XRD(thetas=thetas).simulate(atoms=atoms)
    a = np.array(a)
    c = np.array(c)
    c = c / np.max(c)
    a, c = recast_array(
        x_original=a,
        y_original=c,
        x_new=np.arange(thetas[0], thetas[1], intvl),
    )
    c = c / np.max(c)
    # c_str = "\n".join(["{0:.3f}".format(x) for x in c])
    c_str = sep.join(["{0:.2f}".format(x) for x in c])

    return c_str, c


def text2atoms(response):
    tmp_atoms_array = response.strip("</s>").split("\n")
    # tmp_atoms_array= [element for element in tmp_atoms_array  if element != '']
    # print("tmp_atoms_array", tmp_atoms_array)
    lat_lengths = np.array(tmp_atoms_array[1].split(), dtype="float")
    lat_angles = np.array(tmp_atoms_array[2].split(), dtype="float")

    lat = Lattice.from_parameters(
        lat_lengths[0],
        lat_lengths[1],
        lat_lengths[2],
        lat_angles[0],
        lat_angles[1],
        lat_angles[2],
    )
    elements = []
    coords = []
    for ii, i in enumerate(tmp_atoms_array):
        if ii > 2 and ii < len(tmp_atoms_array):
            # if ii>2 and ii<len(tmp_atoms_array)-1:
            tmp = i.split()
            elements.append(tmp[0])
            coords.append([float(tmp[1]), float(tmp[2]), float(tmp[3])])

    atoms = Atoms(
        coords=coords,
        elements=elements,
        lattice_mat=lat.lattice(),
        cartesian=False,
    )
    return atoms


def relax_atoms(
    atoms=None,
    calculator=None,
    fmax=0.05,
    nsteps=150,
    constant_volume=False,
):
    from ase.optimize.fire import FIRE
    from ase.constraints import ExpCellFilter

    if calculator is None:
        return atoms

    t1 = time.time()
    ase_atoms = atoms.ase_converter()
    ase_atoms.calc = calculator

    ase_atoms = ExpCellFilter(ase_atoms, constant_volume=constant_volume)
    # TODO: Make it work with any other optimizer
    dyn = FIRE(ase_atoms)
    dyn.run(fmax=fmax, steps=nsteps)
    en = ase_atoms.atoms.get_potential_energy()
    final_atoms = ase_to_atoms(ase_atoms.atoms)
    t2 = time.time()
    return final_atoms


def gen_atoms(
    prompt="",
    model=None,
    tokenizer="",
    max_new_tokens=1024,
    alpaca_prompt="",
    instruction="Below is a description of a material.",
    device="cuda",
):
    """Generate the structure for one prompt (None if it cannot be parsed)."""
    return gen_atoms_batch(
        prompts=[prompt],
        instructions=[instruction],
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        alpaca_prompt=alpaca_prompt,
        device=device,
    )[0]


def get_crystal_string_t(atoms):
    lengths = atoms.lattice.abc  # structure.lattice.parameters[:3]
    angles = atoms.lattice.angles
    atom_ids = atoms.elements
    frac_coords = atoms.frac_coords

    crystal_str = (
        " ".join(["{0:.2f}".format(x) for x in lengths])
        + "\n"
        + " ".join([str(int(x)) for x in angles])
        + "\n"
        + "\n".join(
            [
                str(t) + " " + " ".join(["{0:.3f}".format(x) for x in c])
                for t, c in zip(atom_ids, frac_coords)
            ]
        )
    )

    # crystal_str = atoms_describer(atoms) + "\n*\n" + crystal_str
    return crystal_str


def gen_atoms_batch(
    prompts=[],
    instructions=[],
    model=None,
    tokenizer=None,
    max_new_tokens=1024,
    alpaca_prompt="",
    device="cuda",
    sample=False,
    return_text=False,
):
    """Generate one structure per prompt, running all prompts through the model together.

    Returns a list with one Atoms object per prompt, or None where the
    generated text could not be parsed into a structure.

    sample=False (the default) always picks the most likely next token, so
    the same prompt always gives the same structure. sample=True draws every
    token at random from the probabilities the model assigns, so the same
    prompt gives a different structure each time; call torch.manual_seed()
    beforehand to make the draws repeatable.

    return_text=True also returns the generated texts: the result is then
    (list of Atoms or None, list of texts).
    """
    texts = [
        # The output slot is left blank: that is what the model fills in.
        alpaca_prompt.format(instruction, prompt, "")
        for instruction, prompt in zip(instructions, prompts)
    ]
    # Prompts differ in length. Padding goes on the left so that every prompt
    # ends exactly where the generated text begins.
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=len(texts) > 1,
        padding_side="left",
    ).to(device)
    if sample:
        # Draw from the model's probabilities exactly as they are. The three
        # values below switch off every adjustment: temperature 1.0 leaves
        # the probabilities unchanged, top_k=0 and top_p=1.0 keep all tokens.
        # They must be written out, because many models ship their own
        # defaults (for example temperature 0.6 or top_k 20) that would
        # otherwise be used silently.
        how_to_pick = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0)
    else:
        how_to_pick = dict(do_sample=False)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        **how_to_pick,
    )
    responses = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    atoms_list = []
    generated_texts = []
    for response in responses:
        try:
            response = response.split("# Output:")[1].split("</s>")[0].rstrip()
            generated_texts.append(response)
            atoms_list.append(text2atoms(response))
        except Exception as exp:
            print(exp)
            atoms_list.append(None)
            if len(generated_texts) < len(atoms_list):
                # The text has no output section; keep all of it.
                generated_texts.append(response)
    if return_text:
        return atoms_list, generated_texts
    return atoms_list


def get_figlet():
    x = """
         _                   _____ _____ _______ 
    /\  | |                 / ____|  __ \__   __|
   /  \ | |_ ___  _ __ ___ | |  __| |__) | | |   
  / /\ \| __/ _ \| '_ ` _ \| | |_ |  ___/  | |   
 / ____ \ || (_) | | | | | | |__| | |      | |   
/_/    \_\__\___/|_| |_| |_|\_____|_|      |_|   
   """
    return x


def processed(
    x=[],
    y=[],
    x_range=[0, 90],
    intvl=0.3,
    sigma=0.05,
    # sigma=0.05,
    recast=True,
    tol=0.1,
    background_subs=False,
):
    """Process the spectrum: background removal and peak sharpening."""
    y = np.array(y, dtype="float")
    if background_subs:

        # 1. Baseline correction
        background = baseline_als(y, lam=10000, p=0.01)
        y_corrected = y - background
    else:
        y_corrected = y

    # 2. Normalize the corrected spectrum
    y_corrected = y_corrected / np.max(y_corrected)

    # 3. Generate new x-axis values
    x_new = np.arange(x_range[0], x_range[1], intvl)

    # 4. Recast the spectrum onto the new grid
    if recast:
        x, y_corrected = recast_array(
            x_original=x, y_original=y_corrected, x_new=x_new, tol=tol
        )

    # 5. Sharpen the peaks using Gaussian filtering
    y_sharp = sharpen_peaks(y_corrected, sigma=sigma)
    # y_sharp = sharpen_peaks(y_corrected, sigma=sigma)
    # y_sharp = sharpen_peaks(y_corrected, sigma=sigma)

    # 6. Final normalization
    if np.max(y_sharp) > 0:
        y_sharp = y_sharp / np.max(y_sharp)

    # y_sharp = y_sharp / np.max(y_sharp)
    return x_new, y_sharp


def main_spectra(
    spectra=[],
    formulas=[],
    model=None,
    tokenizer=None,
    calculator=None,
    device="cpu",
    max_new_tokens=1024,
    intvl=0.3,
    thetas=[0, 90],
    filename=None,
    panels=[
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
    ],
    fmax=0.05,
    nsteps=150,
    alpaca_prompt="",
):
    the_grid = GridSpec(len(spectra), 4)
    plt.rcParams.update({"font.size": 18})
    plt.figure(figsize=(16, 4 * len(spectra)))
    count = 0
    atoms_array = []
    for ii, cccc in enumerate(spectra):

        plt.subplot(the_grid[ii, 1])
        # plt.plot(cccc,label='Target')
        targ = spectra[ii][1]
        cccc = targ
        y_new_str = spectra[ii][0]
        # atoms1 = Atoms.from_dict(
        #     get_jid_data(jid=filename, dataset="dft_3d")["atoms"]
        # )
        # y_new_str,cccc = smooth_xrd(atoms=atoms1,intvl=0.3)

        title = "(" + panels[count] + ") " + "Input XRD"
        count += 1
        plt.title(title)

        plt.plot(cccc, c="red")
        plt.ylim([-0.02, 1])
        plt.xticks([0, 150, 300], [0, 45, 90])
        plt.xlabel(r"$2\theta$")
        plt.tight_layout()
        formula = formulas[ii]  # atoms1.composition.reduced_formula
        print("formula", formula)
        info = {}
        info["instruction"] = "Below is a description of a material."
        info["input"] = (
            "The chemical formula is "
            + formula
            # + " The  "
            + " The  "
            + "XRD"
            # "The chemical elements are "
            # + Composition.from_string(formula).search_string
            + " is "
            + y_new_str
            + "."
            + " Generate atomic structure description with lattice lengths, angles, coordinates and atom types."
        )
        # print(info)
        atoms = gen_atoms(
            prompt=info["input"],
            model=model,
            alpaca_prompt=alpaca_prompt,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
        )
        # print(atoms)
        atoms_array.append(atoms)
        plt.subplot(the_grid[ii, 2])
        y_new_str, cccc = smooth_xrd(atoms=atoms, intvl=intvl, thetas=thetas)
        # x, d_hkls1, y = XRD().simulate(atoms=optim)
        # y=np.array(y)/max(y)
        # plt.bar(x,y,label='DiffractGPT+ALIGNN-FF')
        # mae=round(stats.pearsonr(targ, cccc)[0], 2) #
        mae = round(mean_absolute_error(targ, cccc), 3)
        # plt.title('DiffractGPT'+str(mae))
        plt.plot(cccc, c="blue")
        plt.xticks([0, 150, 300], [0, 45, 90])
        plt.ylim([-0.02, 1])

        plt.xlabel(r"$2\theta$")
        plt.tight_layout()
        title = "(" + panels[count] + ") " + "DGPT" + " (" + str(mae) + ")"
        count += 1
        plt.title(title)
        # plt.legend()
        # from alignn.ff.ff import AlignnAtomwiseCalculator
        # calculator = AlignnAtomwiseCalculator()
        calculator = None
        optim = relax_atoms(
            atoms=atoms, calculator=calculator, fmax=fmax, nsteps=nsteps
        )

        # x, d_hkls1, y = XRD().simulate(atoms=atoms1)
        # y=np.array(y)/max(y)
        # plt.bar(x,y,label='Target')

        plt.subplot(the_grid[ii, 3])
        y_new_str, cccc = smooth_xrd(atoms=optim, intvl=intvl, thetas=thetas)
        # x, d_hkls1, y = XRD().simulate(atoms=optim)
        # y=np.array(y)/max(y)
        # plt.bar(x,y,label='DiffractGPT+ALIGNN-FF')
        # mae=round(stats.pearsonr(targ, cccc)[0], 2)
        mae = round(mean_absolute_error(targ, cccc), 3)
        # plt.title('DiffractGPT-A'+str(mae))
        plt.plot(cccc, c="green")
        plt.xticks([0, 150, 300], [0, 45, 90])
        plt.xlabel(r"$2\theta$")
        plt.ylim([-0.02, 1])

        title = "(" + panels[count] + ") " + "DGPT+AFF" + " (" + str(mae) + ")"
        count += 1
        plt.title(title)
        plt.tight_layout()
    if filename is not None:
        plt.savefig(filename)
        plt.close()
    # plt.xlim([0,90])
    # plt.legend()


def parse_formula(formula):
    def expand_group(element_dict, group, multiplier):
        """Expand nested groups with multipliers."""
        for elem, count in group.items():
            element_dict[elem] += count * multiplier

    def get_elements_and_count(group):
        """Extract elements and their counts from a string group."""
        elements = defaultdict(int)
        # Capture elements and their counts, ignoring charge notations
        matches = re.findall(r"([A-Z][a-z]?)(\d*)", group)
        for element, count in matches:
            elements[element] += int(count) if count else 1
        return elements

    # Remove all charge descriptions (e.g., ^4+, ^3-, etc.)
    formula = re.sub(r"\^\d*[\+\-]?", "", formula)

    # Remove underscores which may indicate counts
    formula = formula.replace("_", "")

    # Pattern to capture element groups (e.g., (CO3)4)
    pattern = r"\(([^()]+)\)(\d+)"
    element_dict = defaultdict(int)

    # Extract all parenthesized groups and process them
    while re.search(pattern, formula):
        matches = re.findall(pattern, formula)
        for group, multiplier in matches:
            elements = get_elements_and_count(group)
            expand_group(element_dict, elements, int(multiplier))
            formula = formula.replace(f"({group}){multiplier}", "", 1)

    # Process remaining non-parenthesized elements
    remaining_elements = get_elements_and_count(formula)
    expand_group(element_dict, remaining_elements, 1)

    # Construct the compact formula
    compact_formula = "".join(
        f'{elem}{count if count > 1 else ""}'
        for elem, count in sorted(element_dict.items())
    )
    return compact_formula


def load_exp_file(
    filename="", formula="", intvl=0.3, background_subs=True, tol=0.1
):
    # df = pd.read_csv(
    #     filename,
    #     skiprows=1,
    #     sep=" ",
    #     engine="python",
    # )

    df = pd.read_csv(
        filename,
        skiprows=1,
        # sep=r"[ ,]+",
        # sep=r"[,\t ]+",
        sep=None,
        engine="python",
        names=["X", "Y"],
        comment="#",
    )

    # df = pd.read_csv(filename, skiprows=1, sep=" ", names=["X", "Y"], comment="#")
    print("df")
    print(df)

    if ".txt" in filename:

        with open(filename, "r") as f:
            lines = f.read().splitlines()
        for i in lines:
            if "##IDEAL CHEMISTRY=" in i:
                if formula is None:
                    ideal_chemistry = i.split("IDEAL CHEMISTRY=")[1]
                    formula = ideal_chemistry.split(";")[0].strip()
                    formula = re.sub(r"\^[0-9]*[+-]\^", "", formula)
                    formula = formula.replace("&#183;", "·")
                    formula = formula.replace("_", "")

                    formula = Composition.from_string(formula).reduced_formula

                    # tmp = (
                    #    i.split("##IDEAL CHEMISTRY=")[1]
                    #    .replace("_", "")
                    #    .split("&#")[0]
                    # )
                    # formula = parse_formula(tmp)
                    # print(formula, i)

    else:
        if formula is None:
            formula = filename.split(".dat")[0]
    x = df["X"].values
    y = df["Y"].values
    # if df["Z"].isnull()[0]:
    #     y = df["Y"].values
    # else:
    #     y = df["Z"].values
    y = np.array(y, dtype="float")
    y = y / np.max(y)

    step_size = df["X"].iloc[1] - df["X"].iloc[0]
    min_peak_separation_degrees = 0.5
    distance = int(min_peak_separation_degrees / step_size)
    print("distance", distance)
    if distance < 1:
        distance = 1
    print(f"Step size: {step_size:.4f}°")
    num_peaks = 20
    peaks, props = find_peaks(
        y,
        height=0.05,  # At least 5% of max intensity
        # height=0.08,  # At least 5% of max intensity
        prominence=0.02,  # Must stand out by 2%
        # prominence=0.02,  # Must stand out by 2%
        distance=distance,  # At least 0.5° apart
    )

    print(f"Found {len(peaks)} peaks")

    # print("peaks",peaks)
    # Get top N peaks by intensity
    top_indices = np.argsort(props["peak_heights"])[::-1][:num_peaks]
    top_peaks = peaks[top_indices]
    two_theta = df["X"].values
    intensity_norm = y
    top_peaks_sorted = top_peaks[np.argsort(two_theta[top_peaks])]

    # Create list of (2θ, intensity)

    # Get top 20 peaks by intensity
    if len(peaks) > num_peaks:
        top_indices = np.argsort(props["peak_heights"])[::-1][:num_peaks]
        peaks = peaks[top_indices]
        peaks = peaks[np.argsort(df["X"].iloc[peaks])]  # Sort by position

    peak_list = [
        (round(two_theta[p], 2), round(intensity_norm[p], 2))
        for p in top_peaks_sorted
    ]

    # peak_text = ", ".join([f"{t}°({i})" for t, i in peak_list]])
    peak_text = ", ".join([f"{t}°({i})" for t, i in peak_list])
    prompt = (
        "The chemical formula is: "
        + formula
        + "\n"
        + "The XRD pattern shows main peaks at: "
        + peak_text
        + "\n"
        + "Generate atomic structure description with lattice lengths, angles, coordinates and atom types."
    )

    # x, y_corrected = processed(
    #    x=x, y=y, intvl=intvl, background_subs=background_subs, tol=tol
    # )
    # return formula, x, y_corrected
    return formula, x, peak_text


def post_patch_loss_function(model):
    current_model = model
    while hasattr(current_model, "model"):
        try:
            # model.loss_function starts as a dict to a loss fx
            # We invoke it to save it
            current_model.loss_function = current_model.loss_function()
        except:
            # Failed means we already invoked it, and we need args to the loss fx
            pass
        pass
        current_model = current_model.model
    pass
    try:
        current_model.loss_function = current_model.loss_function()
    except:
        pass
    return model


pass
