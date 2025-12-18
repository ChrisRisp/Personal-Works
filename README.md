# Personal-Works
Contains a collection of academic works and relevant code while at JHU

### Applied Game Theory

Includes a project that explores Bitcoin adoption and market manipulation through a game-theoretic and agent-based lens. I model heterogeneous actors including retail users, firms, miners, exchanges, and states as strategic agents who make adoption, trading, and policy decisions while anticipating others’ responses over repeated interactions. By combining agent-based simulation with learning and belief updating (e.g., RL-style policies and Bayesian updates), the work studies when adoption accelerates, stalls, or becomes fragile under manipulation pressure and geopolitical shocks (Introduced by user-specified random interval).

### Image Processing 

A project using the BraTS brain tumor MRI dataset to build a practical meningioma segmentation pipeline focused on accurate masks and volumetric estimation. The primary approach combines classic image processing (Otsu thresholding plus morphological operations) under the assumption that tumors appear as high contrast artifacts and that the tumor region is roughly known for scoping. As a secondary track, I experimented with lightweight deep learning using U-Net as the base model chosen to be feasible to train and deploy on a MacBook M3 Pro. The system ingests DICOM or NIfTI inputs and produces 3D tumor masks that support volume calculation from stacked MRI slices for longitudinal growth/shrink tracking.
