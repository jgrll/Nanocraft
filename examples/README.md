# Nanocraft examples and datasets

This folder contains the examples and the structures described in the Nanocraft paper
(preprint: https://chemrxiv.org/doi/10.26434/chemrxiv.15009532/v1).



## Datasets

The structures are provided as 3 compressed archives (.tar.xz).

* 'dataset1a.tar.xz'
  * CdSe CIF files from COD / Materials Project (zinc blende, wurtzite), optimized with the PBE functional.
  * Zinc blende CdSe nanocrystals generated with different masks, up to 20,000 atoms.
  * Examples of nanocrystals passivated and functionalized with mercaptopropionic acid and oleic acid.
  * 'bonds.dat' and 'coordination.json' files for CdSe.

* 'dataset1b.tar.xz'
  * Wurtzite CdSe nanocrystals generated with different masks, up to 20,000 atoms.

* 'dataset2.tar.xz'
  * CIF files for Au, CdTe (zinc blende), GaN/InGaN, Pt and TiO2 (anatase); the CdTe CIF is also optimized with PBE.
  * Collection of Au nanodots, nanoparticles and nanorods (AuNDs, AuNPs, AuNRs) with their 'bonds.dat' and 'coordination.json' files.
  * A selection of stoichiometric zinc blende CdTe models.
  * GaN wurtzite models and InGaN nanocrystals prepared with the strategies discussed in the paper.
  * TiO2 oxide models generated with various numbers of dangling bonds on surface Ti, with the corresponding 'coordination.json' files and code input.
  * A 25 nm spherical Pt model and its CIF file.

* 'dataset3_si.tar.xz'
  * A subset of 38 CdSe nanocrystals from dataset1 passivated with four shells: thiol, chlorine, ammonia and acetate (3 schemes)
  * The relaxed structures (tight-binding Hamiltonian, xTB) are provided.

Extract one archive:
tar -xJf datasetX.tar.xz


## Other files in this folder

* '1-example\_generation.py': generates bare nanocrystals from a CIF supercell (here CdTe, spherical masks).
* '2-example\_passivation.py: passivates the generated nanocrystals with a charge-based scheme (here Cd–SH / Te–H).
* '3-example\_functionalization.py': attaches ligands (here 3-mercaptopropionic acid) at several surface densities.
* '0-set\_misc' / 'reset\_misc': Bash scripts that reset the files in '../misc/' to their default content.

The scripts are meant to be run in order (1, 2, 3), from this folder.
