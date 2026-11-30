import matplotlib.pyplot as plt
import os
import gams.transfer as gt

os.system('cls')

# Initialization _______________________________________________________________________________________________________

from plot_utils import path, fuel, fuel_metadata, data_processing

regions_FI         = ['FIN0', 'FIW0', 'FIC0', 'FIE0', 'FISW', 'FISE', 'FIUU']  # FIN0 and FIW0 are net producers
regions_conneceted = ['SE01', 'SE03', 'EE00']
regions_all        = regions_FI + regions_conneceted

flow_colors   = [(0.0, 0.8, 1.0), (0.5, 0.8, 1.0),
                 (0.5, 0.8, 0.7), (0.5, 0.8, 0.4), (0.4, 0.6, 0.4), (0.3, 0.5, 0.3), (0.2, 0.4, 0.2),
                 (0.6, 0.6, 0.0), (0.5, 0.5, 0.0), (0.4, 0.4, 0.0)]
flow_hatches  = ['|||', '|||', '---', '---', '---', '---', '---', 'xxx', 'xxx', 'xxx']
flow_metadata = {r: {'color': c, 'hatch': h} for r, c, h in zip(regions_all, flow_colors, flow_hatches)}

t0 = 0*7*24#(31+28+31+30+31+30)*24

# Plot settings ________________________________________________________________________________________________________

def stack_flows(ax, flow, base, flow_metadata): 
    # Stacks regional flows above aggregated generation/consumption base.
    
    cumulative = base

    for f in flow.columns:
        style = flow_metadata[f]
        next_cumulative = cumulative + flow[f]
        ax.fill_between(
            flow.index,
            cumulative,
            next_cumulative,
            facecolor=style['color'],
            edgecolor='white',
            hatch=style['hatch'],
            linewidth=0.1,
            label=f
        )
        cumulative = next_cumulative


def subplot(ax, local, flow, fuel_metadata, flow_metadata, t0):

    colors = [fuel_metadata[code]['color'] for code in local.columns]
    names  = [fuel_metadata[code]['name']  for code in local.columns]
    
    local.set_axis(names, axis=1).plot.area(
        stacked=True, ax=ax, legend=False, xlim=[t0, t0 + 168], color=colors, linewidth=0)

    stack_flows(ax, flow, local.sum(axis=1), flow_metadata)


def format_axes(axs, t0):

    day_end = [t0 + x for x in [24, 48, 72, 96, 120, 144, 168]]
    day_mid = [x - 12 for x in day_end]

    for rowNR, row in enumerate(axs):
        for columnNr, ax in enumerate(row):
            
            # OX: ticks by hours
            
            ax.set_xticks(day_end, [])
            
            # y = -0.05 in axes units: independent of the OY range
            for mid, label in zip(day_mid, ['1', '2', '3', '4', '5', '6', '7']):
                ax.text(mid, -0.05, label, ha='center', va='top', transform=ax.get_xaxis_transform())

            ax.set_xlabel('days', labelpad=8)

            # OY: range is shared by both columns of a row (sharey='row'), tick labels only in the first column

            ax.set_ylim(0, 24 if rowNR < 2 else 8)

            if columnNr == 0:
                ax.yaxis.set_major_locator(plt.MaxNLocator(4))

                tick_labels = ax.get_yticklabels()
                for idx in [0, 1, 3]:
                    if idx < len(tick_labels):
                        tick_labels[idx].set_visible(False)
            else:
                ax.tick_params(labelleft=False)

            # Gridlines

            ax.grid(True, which='major', axis='both', linestyle=':', color='black', linewidth=0.5)
            ax.grid(True, which='minor', axis='y'   , linestyle=':', color='black', linewidth=0.5)


def legend_and_labels(fig, axs):

    handles, labels = [], []
    for ax in axs[0]:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    leg = fig.legend(handles[::-1], labels[::-1], loc='lower center', ncol=6, handlelength=1, handleheight=1, columnspacing=0.6)
    leg.get_frame().set_edgecolor('none')

    axs[0, 0].set_title('Generation and imports [GW]',   fontsize=9)
    axs[0, 1].set_title('Consumption and exports [GW]', fontsize=9)
    plt.subplots_adjust(top=0.94, bottom=0.17, left=0.05, right=0.95, wspace=0, hspace=0)


def plot_regional_balance(gen, con, inflow, outflow, fuel_metadata, flow_metadata, regions_FI, t0, path):

    # Layout
    plt.rcParams['font.size'] = 9
    plt.rcParams['hatch.linewidth'] = 0.5
    fig, axs = plt.subplots(7, 2, figsize=(17/2.54, 23/2.54), squeeze=False, sharey='row')

    # Plot
    for i, region in enumerate(regions_FI):
        subplot(axs[i, 0], gen.loc[region], inflow.loc[region],  fuel_metadata, flow_metadata, t0)
        subplot(axs[i, 1], con.loc[region], outflow.loc[region], fuel_metadata, flow_metadata, t0)

        axs[i, 1].text(0.96, 0.85, region, transform=axs[i, 0].transAxes, fontweight='bold')

    format_axes(axs, t0)
    legend_and_labels(fig, axs)

    plt.savefig(os.path.join(path.output_dir, 'P(r, f, h).png'))


# Data processing ______________________________________________________________________________________________________

def move_shortages(gen, con):

    shortages_present = gen.columns[gen.columns.isin(['Elshortage', 'H2shortage'])]
    shortage = gen[shortages_present]
    
    gen = gen.drop(columns=shortages_present)

    con = con.reindex(gen.index, fill_value=0).join(shortage)

    return gen, con


def flowdata(path):

    # Loading
    result_gdx = gt.Container(path.debug_gdx)
    tr_gnnft  = result_gdx['r_transfer_gnnft'].records

    # Filtering rows and columns
    tr_gnnft = tr_gnnft[tr_gnnft.grid.str.contains('elec')]
    tr_gnnft = tr_gnnft[tr_gnnft.from_node.str.contains('FI') | tr_gnnft.to_node.str.contains('FI')]

    tr_nnt = tr_gnnft.drop(['grid', 'f'], axis=1)

    # Reindexing
    tr_nnt.from_node = tr_nnt.from_node.apply(lambda s: s.split('_', 1)[0])
    tr_nnt.to_node   = tr_nnt.to_node.  apply(lambda s: s.split('_', 1)[0])
    tr_nnt.t         = tr_nnt.t.str.extract(r'(\d+)').astype(int)

    # Swapping nodes to obtain positive values
    tr_nnt.from_node = tr_nnt.from_node.astype(str)
    tr_nnt.to_node = tr_nnt.to_node.astype(str)

    i_negative = tr_nnt.value < 0
    
    tr_nnt.loc[i_negative, ['from_node', 'to_node']] = tr_nnt.loc[i_negative, ['to_node', 'from_node']].to_numpy()
    tr_nnt.loc[i_negative, 'value'] = -tr_nnt.loc[i_negative, 'value']

    return tr_nnt


def flow_table(tr, gen, regions_FI, regions_all, node1, node2):

    # Filtering and pivoting
    flow = tr[tr[node1].isin(regions_FI)]
    flow = flow.pivot(index=[node1, 't'], columns=node2, values='value' ).fillna(0)

    flow = flow[sorted(flow.columns, key=regions_all.index)]

    # Reformating to match gen
    flow.index = flow.index.set_names(['node', 't'])
    flow = flow.reindex(gen.index, fill_value=0)
    flow /= 1e3

    return flow


# Main _________________________________________________________________________________________________________________

gen, con, _ = data_processing(path, fuel, regions_FI, 't')
gen, con    = move_shortages(gen, con)

tr      = flowdata(path)
inflow  = flow_table(tr, gen, regions_FI, regions_all, 'to_node', 'from_node')
outflow = flow_table(tr, gen, regions_FI, regions_all, 'from_node', 'to_node')

plot_regional_balance(gen, con, inflow, outflow, fuel_metadata, flow_metadata, regions_FI, t0, path)